#!/public/home/huangcl/.venv3_10/bin/python
"""用插值后的 pion P0 数据做胶子 Z_R 分段联合拟合.

输入:
    11_fit_hB/01_data/<conf>/hB.npz.
输出:
    03_fig_rep/zr_zt{Z0*100}_{Z1*100}_{Z2*100}_step{Z_STEP*100}.png.
    01_data/zr.npz.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "98_tools"))
from analysis_tools import sem  # noqa: E402  # type: ignore
from output_tools import format_mean_err, save_npz  # noqa: E402  # type: ignore
from renormal_tools import (  # noqa: E402  # type: ignore
    calc_hpert,
    calc_sample_chi2,
    fit_data,
    get_interpolated_data,
    plot_result,
)


@dataclass(frozen=True)
class DataConfig:
    """数据读取与保存配置, 包含组态, 输入目录和输出目录."""

    conf_short: tuple[str, ...]
    data_dir: Path
    save_data_dir: Path
    fig_dir: Path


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
    初始化数据, 拟合和保存配置.

    输出:
    -----
    Data: 数据读取与保存配置.
    Fit: 拟合配置.
    """
    CONF_SHORT = ("c24p29", "c32p29", "e32p29", "f32p30", "h48p32")
    Z0, Z1, Z2 = 0.15, 0.35, 0.50  # fm
    Z_STEP = 0.05  # fm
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
        conf_short=CONF_SHORT,
        data_dir=here.parent / "11_fit_hB" / "01_data",
        save_data_dir=here / "01_data",
        fig_dir=here / "03_fig_rep",
    )
    Fit = FitConfig(
        z0=Z0, z1=Z1, z2=Z2, z_step=Z_STEP,
        p0=FIT_P0, rol=FIT_ROL,
    )
    return Data, Fit


if __name__ == "__main__":

    t_total_begin = time.perf_counter()
    Data, Fit = init()
    hb_by_conf, z_fit = get_interpolated_data(
        Data.conf_short, Data.data_dir,
        Fit.z0, Fit.z2, Fit.z_step)
    _, hpert = calc_hpert(z_fit)
    fit_result = fit_data(
        hb_by_conf, z_fit, Fit.z1, hpert, Fit.z0,
        Fit.z2, Fit.p0, Fit.rol)
    sample_chi2 = calc_sample_chi2(
        hb_by_conf, fit_result, z_fit, Fit.z1, hpert, Fit.z0, Fit.z2)
    print(
        f"sample chi2: {format_mean_err(sample_chi2.mean(), sem(sample_chi2))}")
    save_npz(Data.save_data_dir / "zr.npz",
             **fit_result)
    plot_result(
        hb_by_conf, fit_result, z_fit, hpert,
        Fit.z0, Fit.z1, Fit.z2, Fit.z_step, Data.fig_dir)
    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
