#!/public/home/huangcl/.venv/bin/python
"""fh 常数模型 bAIC 拟合.

输入:
    fh: 01_data/<conf_short>/P<P>/zt<z_turn>/fh.npy.

输出:
    01_data/<conf_short>/P<P>/zt<z_turn>/fit.npy.
    01_data/<conf_short>/P<P>/zt<z_turn>/hB.npy.
    02_fig_rep/<conf_short>/P<P>/zt<z_turn>/_fit.txt.
"""

import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from output_tools import save_npy, save_txt  # noqa: E402  # type: ignore
from fit_tools import calc_cov, fit_aic  # noqa: E402  # type: ignore
from fh_params import FH_PARAMS  # noqa: E402  # type: ignore
from fit_ranges import FH_T_RANGES  # noqa: E402  # type: ignore


@dataclass
class FitConfig:
    """拟合和输入数据配置."""
    conf_short: str
    p: int
    z_turn: int
    nex: int
    z0_nex: int
    t_ranges: dict[int, tuple[int, int]]
    min_fit_length: int
    fh_path: Path
    data_dir: Path
    fig_dir: Path


def init() -> list[FitConfig]:
    """
    初始化全部动量对应的拟合配置.

    输出:
    -----
    Fit_list: 各动量对应的拟合配置.
    """

    CONF_SHORT = "c24p29"
    # CONF_SHORT = "c32p29"
    # CONF_SHORT = "e32p29"
    # CONF_SHORT = "f32p30"
    # CONF_SHORT = "h48p32"
    MOM = [2, 3]
    MIN_FIT = 4

    Fit_list = []
    for p in MOM:
        params = FH_PARAMS[CONF_SHORT][p]
        z_turn = params["z_turn"]
        data_dir = here.parent / "01_data" / \
            CONF_SHORT / f"P{p}" / f"zt{z_turn}"
        fig_dir = here.parent / "02_fig_rep" / \
            CONF_SHORT / f"P{p}" / f"zt{z_turn}"
        Fit_list.append(FitConfig(
            conf_short=CONF_SHORT,
            p=p,
            z_turn=z_turn,
            nex=params["nex"],
            z0_nex=params["z0_nex"],
            t_ranges=FH_T_RANGES[CONF_SHORT][p],
            min_fit_length=MIN_FIT,
            fh_path=data_dir / "fh.npy",
            data_dir=data_dir,
            fig_dir=fig_dir,
        ))
    return Fit_list


def fit_all(fh: np.ndarray, Fit: FitConfig) -> np.ndarray:
    """
    对各 z 的全部有效 tsep 数据做 bAIC 拟合.

    参数:
    -----
    fh: FH 数据, para: sample, nex, tsep, z.
    Fit: 拟合配置.

    输出:
    -----
    fit_result: 拟合参数, para: sample, z.
    """

    n_sample, _, _, n_z = fh.shape
    # para: sample, z
    fit_result = np.full((n_sample, n_z), np.nan)

    for _z in range(n_z):
        t_z_begin = time.perf_counter()
        nex = Fit.z0_nex if _z == 0 else Fit.nex
        t_start, t_end = Fit.t_ranges[_z]
        t_idx = np.arange(t_start, t_end + 1, dtype=int)
        # para: sample, t_idx
        y = fh[:, nex, t_idx, _z]
        # para: x_i, t_idx
        X = np.ones((1, len(t_idx)))
        aic_result, _ = fit_aic(
            X,
            y,
            calc_cov(y),
            Fit.min_fit_length,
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
              f"z_turn: {Fit.z_turn}, z0_nex: {Fit.z0_nex}, "
              f"nex: {Fit.nex}")

        fh = np.load(Fit.fh_path)
        print(f"loaded fh: {Fit.fh_path}, shape={fh.shape}")

        fit_result = fit_all(fh, Fit)
        save_npy(Fit.data_dir / "fit.npy", fit_result, name="fit")
        hB = get_baremat(fit_result, Fit.z_turn)
        save_npy(Fit.data_dir / "hB.npy", hB, name="hB")

        lines = [
            f"conf_short: {Fit.conf_short}",
            f"P: {Fit.p}",
            f"z_turn: {Fit.z_turn}",
            f"nex: {Fit.nex}, z0_nex: {Fit.z0_nex}",
            "model: fh(tsep) = c0",
            "",
        ]
        for _z in range(fit_result.shape[1]):
            lines.append(f"z={_z}: c0={fit_result[:, _z].mean():.6g}")
        save_txt(Fit.fig_dir / "_fit.txt", "\n".join(lines) + "\n")
        pf = importlib.import_module("3_plot_fh")
        pf.plot_one_p(Fit.conf_short, Fit.p, z_turn=Fit.z_turn)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
