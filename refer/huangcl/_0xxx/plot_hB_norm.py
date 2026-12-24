#!/public/home/huangcl/.venv3_10/bin/python
"""读取 11_fit_hB 的逐样本 hB, 绘制同一组态各动量的 hB(p,z)/hB(p,0).

输入:
    11_fit_hB/01_data/<conf_short>/P<p>/hB.npy, para: sample, z.
输出:
    01_fig/hB_norm/hB_norm_full_p0-2-3-4_<conf_short>.png.
    01_fig/hB_norm/hB_norm_tail_p0-2-3-4_<conf_short>.png.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
project_dir = here.parents[1]
sys.path.insert(0, str(project_dir / "98_tools"))

from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar1  # noqa: E402  # type: ignore


@dataclass
class PlotConfig:
    """归一化 hB 绘图配置."""
    conf_list: list[str]
    p_list: list[int]
    z_max: int
    z_tail_start: int
    z_tail_end: int
    full_xlim: list[float]
    full_ylim: list[float]
    tail_xlim: list[float]
    tail_ylim: list[float]
    full_x_offset: float
    tail_x_offset: float
    data_dir: Path
    fig_dir: Path


def init() -> PlotConfig:
    """初始化组态、动量、坐标范围和路径.

    输出:
    -----
    Plot: 归一化 hB 绘图配置.
    """

    CONF_LIST = ["c24p29", "c32p29", "e32p29", "f32p30", "h48p32"]
    P_LIST = [0, 2, 3, 4]
    Z_MAX = 17
    Z_TAIL_START = 10
    Z_TAIL_END = 17
    FULL_XLIM = [-0.5, 17.5]
    FULL_YLIM = [-0.2, 1.2]
    TAIL_XLIM = [9.5, 17.5]
    TAIL_YLIM = [-0.1, 0.3]
    FULL_X_OFFSET = 0.15
    TAIL_X_OFFSET = 0.12

    return PlotConfig(
        conf_list=CONF_LIST,
        p_list=P_LIST,
        z_max=Z_MAX,
        z_tail_start=Z_TAIL_START,
        z_tail_end=Z_TAIL_END,
        full_xlim=FULL_XLIM,
        full_ylim=FULL_YLIM,
        tail_xlim=TAIL_XLIM,
        tail_ylim=TAIL_YLIM,
        full_x_offset=FULL_X_OFFSET,
        tail_x_offset=TAIL_X_OFFSET,
        data_dir=project_dir / "11_fit_hB" / "01_data",
        fig_dir=here.parent / "01_fig" / "hB_norm",
    )


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    Plot = init()
    z_full = np.arange(Plot.z_max + 1, dtype=float)
    z_tail = np.arange(
        Plot.z_tail_start, Plot.z_tail_end + 1, dtype=float)

    for conf_short in Plot.conf_list:
        full_data = {}
        tail_data = {}
        print(f"\n===== conf_short={conf_short} =====")

        for _idx, p in enumerate(Plot.p_list):
            hB_path = Plot.data_dir / conf_short / f"P{p}" / "hB.npy"
            # para: sample, z
            hB = np.load(hB_path)
            print(f"loaded hB: {hB_path}, shape={hB.shape}")

            # para: sample, z
            hB_norm = hB / hB[:, :1]
            # para: z_full
            hB_norm_full = hB_norm[:, :Plot.z_max + 1]
            # para: sample, z_tail
            hB_norm_tail = hB_norm[
                :, Plot.z_tail_start:Plot.z_tail_end + 1]

            mom_gev = calc_momentum_GeV(p, conf_short)
            label = f"P={mom_gev:.2f} GeV"
            full_data[label] = (
                z_full, hB_norm_full.mean(axis=0), sem(hB_norm_full), _idx)
            tail_data[label] = (
                z_tail, hB_norm_tail.mean(axis=0), sem(hB_norm_tail), _idx)

        full_path = (
            Plot.fig_dir / f"hB_norm_full_p0-2-3-4_{conf_short}.png")
        plot_errbar1(
            full_data, full_path,
            xlabel="z/a", ylabel="hB(p,z)/hB(p,0)",
            xlim=Plot.full_xlim, ylim=Plot.full_ylim,
            title=f"normalized bare matrix, {conf_short}",
            x_offset=Plot.full_x_offset,
            show_xgrid=True, show_ygrid=True,
            legend_loc="upper right",
        )

        tail_path = (
            Plot.fig_dir / f"hB_norm_tail_p0-2-3-4_{conf_short}.png")
        plot_errbar1(
            tail_data, tail_path,
            xlabel="z/a", ylabel="hB(p,z)/hB(p,0)",
            xlim=Plot.tail_xlim, ylim=Plot.tail_ylim,
            title=f"normalized bare matrix tail, {conf_short}",
            x_offset=Plot.tail_x_offset,
            show_xgrid=True, show_ygrid=True,
            legend_loc="upper right",
        )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
