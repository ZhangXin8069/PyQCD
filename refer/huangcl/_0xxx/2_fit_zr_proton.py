#!/public/home/huangcl/.venv3_10/bin/python
"""用参考 hB 数据做胶子 Z_R 分段联合拟合.

输入:
    /public/group/imp/zengch/LQCD/renorma/result/hB_data/<file>.npz.
输出:
    01_data/zr_proton.npz.
    03_fig_rep/proton/zr_zt{Z0*100}_{Z1*100}_{Z2*100}_step{Z_STEP*100}.png.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "98_tools"))
from analysis_tools import sem  # noqa: E402  # type: ignore
from output_tools import format_mean_err, save_npz  # noqa: E402  # type: ignore
from snsc_params import get_conf  # noqa: E402  # type: ignore
from renormal_tools import (  # noqa: E402  # type: ignore
    calc_hpert,
    calc_sample_chi2,
    fit_data,
    plot_result,
)


@dataclass(frozen=True)
class DataConfig:
    """数据读取与保存配置."""

    names: tuple[str, ...]
    file_by_name: dict[str, str]
    data_dir: Path
    save_data_dir: Path
    fig_dir: Path
    exclude_sample_ids: tuple[int, ...]


@dataclass(frozen=True)
class FitConfig:
    """拟合配置, 包含 z 分段区间, 步长, 参数初值和约束半径."""

    z0: float
    z1: float
    z2: float
    z_step: float
    p0: dict[str, float]
    rol: dict[str, float]


def init() -> tuple[DataConfig, FitConfig]:
    """
    初始化参考数据、拟合参数和保存路径.

    输出:
    -----
    Data: 数据读取与保存配置.
    Fit: 拟合配置.
    """
    NAMES = ("c24p29", "e32p29", "f32p30", "g36p29", "h48p32")
    FILE_BY_NAME = {
        "c24p29": "L24x72_pz0_FeynmenHellman_ex0_tsep7_14.npz",
        "e32p29": "L32x64_pz0_FeynmenHellman_ex0_tsep9_16.npz",
        "f32p30": "L32x96_pz0_FeynmenHellman_ex0_tsep9_17.npz",
        "g36p29": "L36x108_pz0_FeynmenHellman_ex0_tsep9_19.npz",
        "h48p32": "L48x144_dhx0_pz0_FeynmenHellman_ex0_tsep12_24.npz",
    }
    Z0, Z1, Z2 = 0.15, 0.3, 0.50  # fm
    Z_STEP = 0.05  # fm
    EXCLUDE_SAMPLE_IDS = (684, 1102)
    FIT_P0 = {
        "k": 0.77,
        "logLambda": np.log(0.08),
        "d": -0.09,
        "m0": -0.04,
    }
    FIT_ROL = {
        "k": 1000,
        "logLambda": 1000,
        "d": 1000,
        "m0": 1000,
        "g": 1000,
    }

    Data = DataConfig(
        names=NAMES,
        file_by_name=FILE_BY_NAME,
        data_dir=Path(
            "/public/group/imp/zengch/LQCD/renorma/result/hB_data"),
        save_data_dir=here / "01_data",
        fig_dir=here / "03_fig_rep" / "proton",
        exclude_sample_ids=EXCLUDE_SAMPLE_IDS,
    )
    Fit = FitConfig(
        z0=Z0, z1=Z1, z2=Z2, z_step=Z_STEP,
        p0=FIT_P0, rol=FIT_ROL,
    )
    return Data, Fit


def get_interpolated_data(
        names: tuple[str, ...], file_by_name: dict[str, str],
        data_dir: Path, exclude_sample_ids: tuple[int, ...],
        z0: float, z2: float, z_step: float) -> tuple[dict, np.ndarray]:
    """
    读取参考 hB 数据, 从 snsc_params 获取格距, 并插值到公共物理距离网格.

    参数:
    -----
    names: 组态名称.
    file_by_name: 组态名称到参考 hB 文件名的映射.
    data_dir: 参考 hB 数据目录.
    exclude_sample_ids: 需要剔除的样本编号.
    z0: z 网格起点.
    z2: z 网格终点.
    z_step: z 网格步长.

    输出:
    -----
    hb_by_name: 插值后的归一化 hB 数据和格距信息,
        para: [conf], sample, z_idx.
    z_interp: 物理距离, para: z_idx.
    """
    z_interp = np.round(np.arange(z0, z2 + z_step / 2, z_step), 8)
    hb_by_name = {}
    for name in names:
        a_fm = get_conf(name)["lattice_spacing"]
        with np.load(data_dir / file_by_name[name]) as data:
            # para: sample, z
            hb = data["hB"].T
            # para: z
            z_native = data["z"]
        hb = np.delete(hb, exclude_sample_ids, axis=0)
        hb_interp = np.array([
            np.interp(z_interp, z_native, row) for row in hb
        ])
        hb_by_name[name] = {
            "a_fm": a_fm,
            "hb_interp": hb_interp,
        }
    return hb_by_name, z_interp


if __name__ == "__main__":
    t_total_begin = time.perf_counter()
    Data, Fit = init()
    hb_by_name, z_fit = get_interpolated_data(
        Data.names, Data.file_by_name, Data.data_dir,
        Data.exclude_sample_ids, Fit.z0, Fit.z2, Fit.z_step)
    _, hpert = calc_hpert(z_fit)
    fit_result = fit_data(
        hb_by_name, z_fit, Fit.z1, hpert, Fit.z0,
        Fit.z2, Fit.p0, Fit.rol)
    sample_chi2 = calc_sample_chi2(
        hb_by_name, fit_result, z_fit, Fit.z1, hpert, Fit.z0, Fit.z2)
    print(
        f"sample chi2: {format_mean_err(sample_chi2.mean(), sem(sample_chi2))}")
    save_npz(Data.save_data_dir / "zr_proton.npz",
             **fit_result)
    plot_result(
        hb_by_name, fit_result, z_fit, hpert,
        Fit.z0, Fit.z1, Fit.z2, Fit.z_step, Data.fig_dir)
    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
