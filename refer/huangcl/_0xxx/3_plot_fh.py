#!/public/home/huangcl/.venv/bin/python
"""fh 拟合结果的画图.

功能:
    1. plot_fh: 逐 z 画不同 nex 的 fh 误差棒图和 bAIC 拟合直线.
    2. plot_hB_z: 画裸矩阵元 hB 随 z 变化.

输入:
    - fh: 01_data/<conf_short>/P<P>/zt<z_turn>/fh.npy
    - 拟合结果: fit.npy 和 hB.npy
输出:
    - fh 图及 hB 总览图.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import (  # noqa: E402  # type: ignore
    LABEL_FONT_SIZE, LEGEND_FONT_SIZE, PLOT_COLORS, TICK_FONT_SIZE,
    TITLE_FONT_SIZE, plot_errbar,
)
from output_tools import format_mean_err, save_fig  # noqa: E402  # type: ignore
from fh_params import FH_PARAMS  # noqa: E402  # type: ignore
from fit_ranges import FH_T_RANGES  # noqa: E402  # type: ignore


@dataclass
class PlotConfig:
    """画图相关的配置和路径."""
    conf_short: str
    p: int                  # 动量大小 (正值)
    z_turn: int             # ratio 的转折点
    z_list: list[int]       # 需要画的 z 列表
    nex: int                # z>=1 使用的 nex
    z0_nex: int             # z=0 使用的 nex
    fh_xlim: list[float]    # fh 图横轴范围
    fh_ylim: list[float]    # fh 图纵轴范围
    z_xlim: list[float]     # vs z 图共用的横轴范围
    c0_ylim: list[float]    # hB(z) 图纵轴范围
    fh_dir: Path            # fh 图片目录
    hB_dir: Path            # hB 图片目录
    data_dir: Path          # fh 数据和拟合结果所在目录
    t_ranges: dict[int, tuple[int, int]]


def init(conf_short=None, p=None, z_turn=None):
    """
    初始化绘图参数和路径. 参数无输入时, 使用内部定义的数值.

    可选项:
    -----
    conf_short: 组态短名.
    p: 动量大小.
    z_turn: ratio 转折点; 为 None 时按组态和动量从参数字典读取.

    输出:
    -----
    Plot: PlotConfig 实例.
    """

    CONF_SHORT = "c32p29"
    MOM = 0
    Z_LIST = [0, 1, 5, 10, 15]
    FH_XLIM = [0.5, 19.5]
    FH_YLIM = [-0.25, 1.1]
    Z_XLIM = [-0.5, 17.5]
    C0_YLIM = [-0.05, 0.6]

    conf_short = CONF_SHORT if conf_short is None else conf_short
    p = MOM if p is None else p
    plot_params = FH_PARAMS[conf_short][p]
    z_turn = plot_params["z_turn"] if z_turn is None else z_turn
    NEX = plot_params["nex"]
    Z0_NEX = plot_params["z0_nex"]

    data_dir = here.parent / "01_data" / \
        conf_short / f"P{p}" / f"zt{z_turn}"
    fig_dir = here.parent / "02_fig_rep" / \
        conf_short / f"P{p}" / f"zt{z_turn}"

    Plot = PlotConfig(
        conf_short=conf_short,
        p=p,
        z_turn=z_turn,
        z_list=Z_LIST,
        nex=NEX,
        z0_nex=Z0_NEX,
        fh_xlim=FH_XLIM,
        fh_ylim=FH_YLIM,
        z_xlim=Z_XLIM,
        c0_ylim=C0_YLIM,
        fh_dir=fig_dir / "fh",
        hB_dir=fig_dir / "hB",
        data_dir=data_dir,
        t_ranges=FH_T_RANGES[conf_short][p],
    )
    return Plot


def make_fig_title(
        name: str, conf_short: str, z: int = None, p: int = None) -> str:
    """
    生成图题, 供本功能目录的全部图共用.

    参数:
    -----
    name: 图的名称, 写在图题最前面.
    conf_short: 组态短标识, 写在图题最后.

    可选项:
    -----
    z: 当前图的 z; 为 None 时不写 z 段.
    p: 动量大小 (正值); 为 None 时不写动量段.

    输出:
    -----
    title: 形如 'Feynman-Hellmann, z=1, |P|=0GeV, c24p29' 的图题.
    """

    title = name
    if z is not None:
        title += f", z={z}"
    if p is not None:
        # 格点动量整数换算为物理动量, 单位 GeV
        p_gev = calc_momentum_GeV(p, conf_short)
        title += f", |P|={p_gev:.3g}GeV"
    title += f", {conf_short}"
    return title


def plot_fh_one_z(
        fh_z: np.ndarray, z: int, fig_path: Path, Plot: PlotConfig,
        c0: np.ndarray = None, with_fit: bool = False) -> None:
    """
    画单个 z 的不同 nex 的 fh 误差棒图及 bAIC 拟合色带.

    参数:
    -----
    fh_z: fh 数据, para: sample, nex, tsep.
    z: 当前绘图的 z.
    fig_path: 图片保存路径.
    Plot: 绘图配置.

    可选项:
    c0: bAIC 拟合参数样本, para: sample.
    with_fit: 是否显示 bAIC 拟合结果和拟合色带.
    """

    # para: tsep
    t_vals = np.arange(fh_z.shape[2], dtype=int)

    # para: 标签 -> (tsep, 均值, 标准误)
    y_data = {}
    for _nex in range(fh_z.shape[1]):
        # para: sample, tsep
        fh_nex = fh_z[:, _nex, :]
        y_data[f"nex={_nex}"] = (t_vals, fh_nex.mean(axis=0), sem(fh_nex))

    fit_data = None
    if with_fit and c0 is not None:
        c0_mean = c0.mean()
        c0_err = sem(c0)
        band_x = np.arange(Plot.t_ranges[z][0], Plot.t_ranges[z][1] + 1,
                           dtype=float)
        fit_band = (
            band_x,
            np.full_like(band_x, c0_mean),
            np.full_like(band_x, c0_err),
        )
        nex = Plot.z0_nex if z == 0 else Plot.nex
        fit_data = {
            (f"c0: {format_mean_err(c0_mean, c0_err)}"
             if _nex == nex else f"nex={_nex}"): (
                fit_band if _nex == nex else None)
            for _nex in range(fh_z.shape[1])
        }

    plot_errbar(
        y_data, fig_path,
        xlabel="t/a", ylabel="fh",
        xlim=Plot.fh_xlim, ylim=Plot.fh_ylim,
        title=make_fig_title("Feynman-Hellmann", Plot.conf_short, z, Plot.p),
        x_offset=0.2,
        fit_data=fit_data,
        fit_x_offset=0.2,
        show_xgrid=True,
        show_ygrid=True,
    )


def plot_fh(
        conf_short=None, p=None, z_turn=None,
        with_fit: bool = False) -> None:
    """
    读取 fh 数据并按配置的 z_list 逐个绘图.

    可选项:
    -----
    conf_short: 组态短名.
    p: 动量大小.
    z_turn: ratio 转折点.
    with_fit: 是否叠加 bAIC 拟合结果及拟合色带.
    """

    Plot = init(conf_short, p, z_turn)
    fh_path = Plot.data_dir / "fh.npy"
    # para: sample, nex, tsep, z
    fh = np.load(fh_path)
    print(f"loaded fh: {fh_path}, shape={fh.shape}")

    for _z in Plot.z_list:
        if _z >= fh.shape[3]:
            raise ValueError(
                f"z={_z} in z_list exceeds Nz={fh.shape[3]} of {fh_path}")

    fit_result = None
    if with_fit:
        fit_path = Plot.data_dir / "fit.npy"
        # para: sample, z
        fit_result = np.load(fit_path)
        print(f"loaded fit result: {fit_path}")

    for _z in Plot.z_list:
        # para: sample, nex, tsep
        fh_z = fh[:, :, :, _z]
        c0 = None
        if with_fit:
            # para: sample
            c0 = fit_result[:, _z]

        fig_path = Plot.fh_dir / \
            f"fh_{Plot.conf_short}_P{Plot.p}_z{_z}.png"
        plot_fh_one_z(
            fh_z, _z, fig_path, Plot, c0, with_fit=with_fit)


def plot_fh_all_z(
        conf_short=None, p=None, z_turn=None,
        with_fit: bool = False) -> None:
    """将所有 z 的拟合 nex 误差棒和 bAIC 拟合色带排在单页 PDF 中."""

    Plot = init(conf_short, p, z_turn)
    fh_path = Plot.data_dir / "fh.npy"
    # para: sample, nex, tsep, z
    fh = np.load(fh_path)
    print(f"loaded fh: {fh_path}, shape={fh.shape}")

    fit_result = None
    if with_fit:
        fit_path = Plot.data_dir / "fit.npy"
        # para: sample, z
        fit_result = np.load(fit_path)
        print(f"loaded fit result: {fit_path}")

    pdf_path = Plot.fh_dir / \
        f"fh_all_z_{Plot.conf_short}_P{Plot.p}.pdf"
    n_col = 3
    n_row = (fh.shape[3] + n_col - 1) // n_col
    fig, axes = plt.subplots(
        n_row, n_col, figsize=(12, 3.5 * n_row), squeeze=False)
    t_vals = np.arange(fh.shape[2], dtype=int)

    for z, ax in enumerate(axes.flat):
        if z >= fh.shape[3]:
            ax.set_visible(False)
            continue

        nex = Plot.z0_nex if z == 0 else Plot.nex
        fh_nex = fh[:, nex, :, z]
        color = PLOT_COLORS[0]
        if with_fit:
            c0 = fit_result[:, z]
            c0_mean = c0.mean()
            c0_err = sem(c0)
            t_start, t_end = Plot.t_ranges[z]
            fit_t = np.array([t_start, t_end], dtype=float)
            ax.fill_between(
                fit_t, c0_mean - c0_err, c0_mean + c0_err,
                facecolor=color, alpha=0.35, linewidth=0, zorder=1.8)
        ax.errorbar(
            t_vals, fh_nex.mean(axis=0), yerr=sem(fh_nex),
            fmt="o", markersize=2, color=color, ecolor=color,
            elinewidth=0.8, capsize=3, capthick=0.8, zorder=3)
        ax.set_xlim(Plot.fh_xlim)
        ax.set_ylim(Plot.fh_ylim)
        ax.set_title(f"z={z}", fontsize=TITLE_FONT_SIZE)
        ax.set_xlabel("t/a", fontsize=LABEL_FONT_SIZE)
        ax.set_ylabel("fh", fontsize=LABEL_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
        ax.set_axisbelow(True)
        ax.xaxis.grid(
            True, which="major", color="0.92", linestyle="--", linewidth=0.6)
        ax.yaxis.grid(
            True, which="major", color="0.92", linestyle="--", linewidth=0.6)

    fig.suptitle(make_fig_title("Feynman-Hellmann", Plot.conf_short, p=Plot.p))
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    save_fig(pdf_path, fig)
    plt.close(fig)


def plot_hB_z(Plot: PlotConfig) -> None:
    """
    绘制由 ratio 拟合结果递推得到的裸矩阵元 hB(z).

    参数:
    -----
    Plot: 绘图配置, 提供横轴范围、组态标识和数据目录.
    """

    hB_path = Plot.data_dir / "hB.npy"
    # para: sample, z
    hB = np.load(hB_path)
    x = np.arange(hB.shape[1], dtype=float)
    y_data = {"hB": (x, hB.mean(axis=0), sem(hB))}
    print(f"loaded hB: {hB_path}")

    figure_path = Plot.hB_dir / \
        f"hB_z_{Plot.conf_short}_P{Plot.p}.png"
    plot_errbar(
        y_data, figure_path,
        xlabel="z/a", ylabel="hB",
        xlim=Plot.z_xlim, ylim=Plot.c0_ylim,
        show_xgrid=True, show_ygrid=True,
        title=make_fig_title("bare matrix", Plot.conf_short, p=Plot.p))


def plot_one_p(conf_short=None, p=None, z_turn=None) -> None:
    """
    绘制单个动量的 fh 拟合图和裸矩阵元 hB 图.

    可选项:
    -----
    conf_short: 组态短名.
    p: 动量大小.
    z_turn: ratio 转折点.
    """

    Plot = init(conf_short, p, z_turn)
    print(f"conf_short: {Plot.conf_short}, P: {Plot.p}")
    plot_fh(Plot.conf_short, Plot.p, Plot.z_turn, with_fit=True)
    plot_fh_all_z(
        Plot.conf_short, Plot.p, Plot.z_turn, with_fit=True)
    plot_hB_z(Plot)


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    plot_one_p()

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
