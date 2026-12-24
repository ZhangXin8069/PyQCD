#!/public/home/huangcl/.venv/bin/python
"""FH 常数模型 bAIC 拟合, 并合并 z=0 ratio 拟合结果.

输入:
    fh: 01_data/<conf_short>/P<P>/fh.npy.
    fit_z0: 01_data/<conf_short>/P<P>/fit_z0.npz.

输出:
    01_data/<conf_short>/P<P>/fit.npy.
    01_data/<conf_short>/P<P>/hB.npy.
"""

import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")
sys.path.insert(0, "/public/home/huangcl/07_pion_gluon_pdf/07_self_ratio_v2")

from output_tools import save_npy  # noqa: E402  # type: ignore
from fit_tools import calc_cov, fit_aic  # noqa: E402  # type: ignore
from fit_ranges import FH_NEX, FH_T_RANGES  # noqa: E402  # type: ignore
from params import PARAMS  # noqa: E402  # type: ignore


@dataclass
class FitConfig:
    """FH 拟合和输入数据配置."""
    conf_short: str
    p: int
    nex: int
    t_ranges: dict[int, tuple[int, int]]
    min_fit_length: int
    fh_path: Path
    fit_z0_path: Path
    data_dir: Path


def init() -> list[FitConfig]:
    """
    初始化全部动量对应的拟合配置.

    输出:
    -----
    Fit_list: 各动量对应的拟合配置.
    """

    # CONF_SHORT = "c24p29"
    # MOM = [0, 2, 3]

    # CONF_SHORT = "c32p29"
    # CONF_SHORT = "e32p29"
    # CONF_SHORT = "f32p30"
    CONF_SHORT = "h48p32"
    MOM = [0]
    # MOM = [0, 2, 3, 4]
    MIN_FIT = 4

    Fit_list = []
    for p in MOM:
        data_dir = here.parent / "01_data" / CONF_SHORT / f"P{p}"
        Fit_list.append(FitConfig(
            conf_short=CONF_SHORT,
            p=p,
            nex=FH_NEX[CONF_SHORT][p],
            t_ranges=FH_T_RANGES[CONF_SHORT][p],
            min_fit_length=MIN_FIT,
            fh_path=data_dir / "fh.npy",
            fit_z0_path=data_dir / "fit_z0.npz",
            data_dir=data_dir,
        ))
    return Fit_list


def fit_all(fh: np.ndarray, z0_c0: np.ndarray, Fit: FitConfig) -> np.ndarray:
    """
    对 z>=1 的 FH 数据做 bAIC 拟合, 并合并 z=0 ratio 拟合结果.

    参数:
    -----
    fh: FH 数据, para: sample, nex, tsep, z.
    z0_c0: z=0 ratio 拟合的 c0, para: sample.
    Fit: 拟合配置.

    输出:
    -----
    fit_result: 各 z 的 ratio 拟合 c0, para: sample, z.
    """

    n_sample, _, _, n_z = fh.shape
    # para: sample, z
    fit_result = np.full((n_sample, n_z), np.nan)
    fit_result[:, 0] = z0_c0

    for _z in range(1, n_z):
        t_z_begin = time.perf_counter()
        t_start, t_end = Fit.t_ranges[_z]
        t_idx = np.arange(t_start, t_end + 1, dtype=int)
        # para: sample, t_idx
        y = fh[:, Fit.nex, t_idx, _z]
        # para: x_i, t_idx
        x = np.ones((1, len(t_idx)))
        n_tsep = len(t_idx)
        data_idx_list = [
            np.arange(_start, _start + _n_keep, dtype=int)
            for _n_keep in range(Fit.min_fit_length, n_tsep + 1)
            for _start in range(n_tsep - _n_keep + 1)
        ]
        aic_result, _ = fit_aic(
            x,
            y,
            calc_cov(y),
            data_idx_list,
            solver="linear",
            param_names=["c0"],
        )
        fit_result[:, _z] = aic_result["c0"]
        print(f"{Fit.conf_short}, p={Fit.p}, z={_z} fit done, time="
              f"{time.perf_counter() - t_z_begin:.2f}s")

    return fit_result


def get_baremat(ratio: np.ndarray, z_turn: int) -> np.ndarray:
    """
    根据逐样本拟合得到的 ratio 递推恢复裸矩阵元 hB.

    参数:
    -----
    ratio: 拟合参数数组, para: sample, z.
    z_turn: ratio 的转折点.

    输出:
    -----
    hB: 裸矩阵元数组, para: sample, z.
    """

    # para: sample, z
    hB = np.empty_like(ratio)
    hB[:, 0] = ratio[:, 0]
    for _z in range(1, ratio.shape[1]):
        if _z <= z_turn:
            hB[:, _z] = ratio[:, _z] * hB[:, _z - 1]
        else:
            hB[:, _z] = ratio[:, _z] * hB[:, z_turn]
    return hB


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    for Fit in init():
        print(f"conf_short: {Fit.conf_short}, P: {Fit.p}, "
              f"nex: {Fit.nex}")

        fh = np.load(Fit.fh_path)
        print(f"loaded fh: {Fit.fh_path}, shape={fh.shape}")
        with np.load(Fit.fit_z0_path) as z0_data:
            z0_c0 = z0_data["c0"]
        print(f"loaded z=0 ratio fit: {Fit.fit_z0_path}, "
              f"shape={z0_c0.shape}")

        fit_result = fit_all(fh, z0_c0, Fit)
        save_npy(Fit.data_dir / "fit.npy", fit_result, name="fit")
        hB = get_baremat(
            fit_result, PARAMS[Fit.conf_short][Fit.p]["z_turn"])
        save_npy(Fit.data_dir / "hB.npy", hB, name="hB")

        pf = importlib.import_module("4_plot_fh")
        pf.plot_one_p(Fit.conf_short, Fit.p)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
