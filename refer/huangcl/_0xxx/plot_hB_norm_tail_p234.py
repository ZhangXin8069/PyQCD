#!/public/home/huangcl/.venv3_10/bin/python
"""读取 11_fit_hB 当前的 P2/P3/P4 hB, 重画归一化尾部图.

输入:
    11_fit_hB/01_data/<conf_short>/P<p>/hB.npy, para: sample, z.
输出:
    01_fig/hB_norm/hB_norm_tail_p2-3-4_<conf_short>.png.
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
    """P2/P3/P4 归一化尾部绘图配置."""
    conf_list: list[str]
    p_list: list[int]
    z_tail_start: int
    z_tail_end: int
    xlim: list[float]
    ylim: list[float]
    x_offset: float
    data_dir: Path
    fig_dir: Path


def init() -> PlotConfig:
    """初始化组态、动量、坐标范围和路径.

    输出:
    -----
    Plot: 绘图配置.
    """

    CONF_LIST = ["c24p29", "c32p29", "e32p29", "f32p30", "h48p32"]
    P_LIST = [2, 3, 4]
    Z_TAIL_START = 10
    Z_TAIL_END = 17
    XLIM = [9.5, 17.5]
    YLIM = [-0.1, 0.3]
    X_OFFSET = 0.12

    return PlotConfig(
        conf_list=CONF_LIST,
        p_list=P_LIST,
        z_tail_start=Z_TAIL_START,
        z_tail_end=Z_TAIL_END,
        xlim=XLIM,
        ylim=YLIM,
        x_offset=X_OFFSET,
        data_dir=project_dir / "11_fit_hB" / "01_data",
        fig_dir=here.parent / "01_fig" / "hB_norm",
    )


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    Plot = init()
    z_tail = np.arange(
        Plot.z_tail_start, Plot.z_tail_end + 1, dtype=float)

    for conf_short in Plot.conf_list:
        raw_data = {}
        for _idx, p in enumerate(Plot.p_list):
            hB_path = Plot.data_dir / conf_short / f"P{p}" / "hB.npy"
            # para: sample, z
            hB = np.load(hB_path)
            # para: sample, z
            hB_norm = hB / hB[:, :1]
            # para: sample, z_tail
            hB_norm_tail = hB_norm[
                :, Plot.z_tail_start:Plot.z_tail_end + 1]
            p_gev = calc_momentum_GeV(p, conf_short)
            raw_data[f"P={p_gev:.2f} GeV"] = (
                z_tail, hB_norm_tail.mean(axis=0), sem(hB_norm_tail), _idx)

        fig_path = (
            Plot.fig_dir /
            f"hB_norm_tail_p2-3-4_{conf_short}.png")
        plot_errbar1(
            raw_data, fig_path,
            xlabel="z/a", ylabel="hB(p,z)/hB(p,0)",
            xlim=Plot.xlim, ylim=Plot.ylim,
            title=f"normalized bare matrix tail, {conf_short}",
            x_offset=Plot.x_offset,
            show_xgrid=True, show_ygrid=True,
            legend_loc="upper right",
        )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
