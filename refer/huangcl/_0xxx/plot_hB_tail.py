#!/public/home/huangcl/.venv3_10/bin/python
"""读取 11_fit_hB 中的逐样本 hB, 绘制 5 个组态在大 z 区域的动量对比图.

输入:
    ../11_fit_hB/01_data/<conf_short>/P<P>/hB.npy, 第 0 轴为 sample, 第 1 轴为 z.
输出:
    01_fig/hB_z10-17_<conf_short>.png.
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
class TailPlotConfig:
    """大 z 区域 hB 对比绘图配置."""
    conf_list: list[str]
    p_list: list[int]
    z_start: int
    z_end: int
    xlim: list[float]
    ylim: list[float]
    x_offset: float
    input_dir: Path
    output_dir: Path


def init() -> TailPlotConfig:
    """初始化组态, 动量, 坐标范围和数据路径.

    输出:
    -----
    TailPlot: 大 z 区域 hB 对比绘图配置.
    """

    CONF_LIST = [
        "c24p29",
        "c32p29",
        "e32p29",
        "f32p30",
        "h48p32",
    ]
    P_LIST = [2, 3, 4]
    Z_START = 10
    Z_END = 17
    XLIM = [9.5, 17.5]
    YLIM = [-0.02, 0.1]
    X_OFFSET = 0.08

    return TailPlotConfig(
        conf_list=CONF_LIST,
        p_list=P_LIST,
        z_start=Z_START,
        z_end=Z_END,
        xlim=XLIM,
        ylim=YLIM,
        x_offset=X_OFFSET,
        input_dir=project_dir / "11_fit_hB" / "01_data",
        output_dir=here.parent / "01_fig",
    )


def load_hB_tail(
    hB_path: Path,
    z_start: int,
    z_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """读取 hB 并截取指定 z 区间.

    参数:
    -----
    hB_path: hB.npy 文件路径.
    z_start: 起始 z, 包含端点.
    z_end: 结束 z, 包含端点.

    输出:
    -----
    tail: 截取后的 hB, 第 0 轴为 sample, 第 1 轴为 z.
    z: 截取区间对应的 z 坐标.
    """

    # para: sample, z
    hB = np.load(hB_path)
    if hB.ndim != 2:
        raise ValueError(f"hB must be 2D, got shape={hB.shape}")
    if z_end >= hB.shape[1]:
        raise ValueError(
            f"z_end={z_end} exceeds Nz={hB.shape[1]} of {hB_path}")

    # para: sample, z
    tail = hB[:, z_start:z_end + 1]
    # para: z
    z = np.arange(z_start, z_end + 1, dtype=float)
    return tail, z


def plot_conf_tail(
    conf_short: str,
    TailPlot: TailPlotConfig,
) -> None:
    """绘制单个组态中不同动量在指定 z 区间的 hB 误差棒对比图.

    参数:
    -----
    conf_short: 组态短名.
    TailPlot: 绘图配置.
    """

    raw_data = {}
    for _i, _p in enumerate(TailPlot.p_list):
        hB_path = TailPlot.input_dir / conf_short / f"P{_p}" / "hB.npy"
        # para: sample, z
        tail, z = load_hB_tail(
            hB_path, TailPlot.z_start, TailPlot.z_end)
        print(f"loaded hB: {hB_path}, shape={tail.shape}")

        _mom_gev = calc_momentum_GeV(_p, conf_short)
        _label = f"P={_mom_gev:.2f} GeV"
        # para: z
        _mean = tail.mean(axis=0)
        # para: z
        _err = sem(tail)
        raw_data[_label] = (z, _mean, _err, _i)

    figure_path = (
        TailPlot.output_dir / f"hB_z{TailPlot.z_start}-{TailPlot.z_end}_"
        f"{conf_short}.png")
    plot_errbar1(
        raw_data,
        figure_path,
        xlabel="z/a",
        ylabel="hB",
        xlim=TailPlot.xlim,
        ylim=TailPlot.ylim,
        title=f"bare matrix, {conf_short}",
        x_offset=TailPlot.x_offset,
        show_xgrid=True,
        show_ygrid=True,
        legend_loc="upper right",
    )


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    TailPlot = init()
    for conf_short in TailPlot.conf_list:
        plot_conf_tail(conf_short, TailPlot)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
