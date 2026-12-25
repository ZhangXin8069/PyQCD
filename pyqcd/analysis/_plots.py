"""通用图表工具模块（`pyqcd.analysis._plots`）
==========================================

一、模块定位
------------
本模块是 ``pyqcd.analysis`` 子包的统一 matplotlib 图表基元层，独立实现并
功能对齐参考脚本 ``refer/huangcl/98_tools/analysis_tools.py`` 的图表全集。
``_ratio2pt``、``_ana_ratio``、``_fh``、``_proton_energy`` 等工作流模块以及
``pyqcd.testing`` 的示例/契约测试都通过本模块出图，避免各处重复维护绘图样式。
本模块只负责“把已经算好的数组画成 PNG”，不读取实验/格点数据、不执行拟合，
也不创建输出目录。

二、绘图与数据约定
------------------
* **后端与生命周期**：每个对外画图函数在函数体内延迟导入 matplotlib，并通过
  ``_backend()`` 强制使用 ``Agg`` 无界面后端，创建 Figure 保存后调用
  ``plt.close(fig)`` 释放资源。函数返回保存路径字符串，便于上游累积到
  ``result["saved"]``；matplotlib/文件系统异常不吞掉，直接向上抛出。
* **配色**：``DEFAULT_PLOT_COLORS`` 为 10 色十六进制列表（与参考工具一致）。
  ``plot_errbar`` 与 ``plot_hist`` 从第 0 个颜色开始循环取色；``plot_scatter``
  从第 1 个颜色开始循环（为可选水平参考线保留第 0 色）。
* **多组错位**：``_offsets(n, x_offset)`` 返回对称线性分布，第 i 组横坐标
  偏移为 ``x + offsets[i]``；当组数 ``n <= 1`` 时返回 ``[0.0]``。默认
  ``x_offset=0.3``，多个系列在同一横坐标上左右错开避免误差棒重叠。
* **数据入参**：误差棒接口 ``y_data`` 为 ``{label: (y_mean, y_err)}``；
  散点接口为 ``{label: y}``；直方图接口为 ``{label: 一维样本数组}``。
  输入一般是一维 ``np.ndarray``（或可被 ``np.asarray(..., dtype=float64)``
  转换的序列），样本轴已在调用前解包；本模块不改变输入数组内容。
* **直方图统计**：``plot_hist`` 对每组样本调用 ``sem_fn(v, jackknife=jackknife)``
  （默认取 ``pyqcd.analysis._disconnected.sem``，该处默认使用 jackknife 标准误
  公式，并通过 ``jackknife`` 参数切换），在图例标签里以
  ``"{label} {mean:.3g}({sem:.3g})"`` 标注；所有组共用同一横轴范围
  ``[vmin - 0.15*span, vmax + 0.15*span]``，分箱数取
  ``int(sqrt(第一组样本长度))``，柱体透明叠加（``alpha=0.35``）。
* **统一返回**：所有公共画图函数返回 ``save_path``（``str``），不返回 Figure
  或 Axes；因此调用方必须在调用前自行 ``os.makedirs`` 创建目标目录。

三、公开 API 一览
-----------------
* ``DEFAULT_PLOT_COLORS``：10 色默认调色板（``list[str]``）。
* ``plot_errbar(x, y_data, save_path, ...)``：多组误差棒图，支持横向错位与
  ``[band_y_down, band_y_up]`` 灰色拟合色带。
* ``plot_scatter(x, y_data, save_path, ...)``：多组散点图，支持 ``y=hline_y``
  水平参考线（例如 ``chi2/dof=1``）。
* ``plot_hist(data_dict, save_path, ...)``：多组直方图，图例自动带均值
  ``mean(sem)`` 标注。
* ``plot_single_errbar`` / ``plot_single_chi2``：单组数据的误差棒/卡方散点
  封装，默认小图尺寸 ``(6.4, 4.8)``、dpi=150。
* ``plot_multi_errbars`` / ``plot_multi_chi2`` / ``plot_multi_scatter``：
  多组对比封装，默认画布 ``(10, 6)``、dpi=150。
* ``get_peak_memory_gb()``：读取当前进程峰值常驻内存并按 ``ru_maxrss /
  1024**2`` 换算（Linux 下 ``ru_maxrss`` 单位为 KiB，结果为 GiB；历史日志
  以 GB 标注）。

四、数据流与上下游
------------------
* **上游调用方**：
  - ``_ratio2pt.plot_ratio_fits`` 调用 ``plot_single_errbar`` /
    ``plot_single_chi2``；
  - ``_ana_ratio.plot_all`` 调用 ``plot_single_errbar`` / ``plot_single_chi2`` /
    ``plot_multi_errbars`` / ``plot_multi_chi2``；
  - ``_fh.plot_fh`` 调用 ``plot_errbar`` 与 ``plot_scatter``；
  - ``_ratio2pt.run_ratio2pt``、``_proton_energy.run_energy``、
    ``_bare_matrix`` 等调用 ``get_peak_memory_gb`` 打印内存峰值。
* **下游**：matplotlib 的 ``pyplot``、``numpy`` 以及
  ``_disconnected.sem``（仅 ``plot_hist`` 延迟导入默认误差函数）。
* 本模块不写除图像之外的文件；图像路径完全由调用方传入。

五、最小使用示例
----------------
.. code-block:: python

    import numpy as np
    from pyqcd.analysis._plots import (
        plot_errbar, plot_scatter, plot_hist, plot_single_chi2,
    )

    x = np.arange(8)
    # 误差棒：两组数据自动横坐标对称错开
    plot_errbar(
        x,
        {"Pz=2": (mean_a, err_a), "Pz=4": (mean_b, err_b)},
        "/tmp/errbar.png",
        xlabel="t", ylabel="C(t)",
        show_band=True,
        band_x=np.array([2.0, 5.0]),
        band_y_down=np.array([0.4, 0.4]),
        band_y_up=np.array([0.6, 0.6]),
    )
    # 直方图：样本为一维数组
    plot_hist({"x_dir": samples_x, "y_dir": samples_y},
              "/tmp/hist.png", xlabel="ratio value", jackknife=True)
    # 卡方散点：自动绘制 y=1 虚线参考线
    plot_single_chi2(x, chi2_mean, "/tmp/chi2.png", label="chi2/dof")

六、注意事项、边界与兼容约定
----------------------------
1. **路径目录**：``save_path`` 的父目录必须存在；本模块不做 ``makedirs``。
2. **色带参数**：``plot_errbar`` 仅在 ``show_band=True`` 时调用
   ``fill_between(band_x, band_y_down, band_y_up, ...)``，此时三个参数都必须
   提供且长度匹配；否则 matplotlib 会报参数错误。
3. **散点颜色偏移**：``plot_scatter`` 的组颜色索引是
   ``(i + 1) % len(plot_colors)``，与 ``plot_errbar`` / ``plot_hist`` 的
   ``i % len(plot_colors)`` 不同；自定义调色板时注意。
4. **空输入/长度**：``plot_hist`` 要求 ``data_dict`` 非空，内部
   ``min(...)``/``max(...)`` 以及分箱数依赖第一组样本；各函数未做空数组
   专门校验，异常由 numpy/matplotlib 抛出。
5. **直方图 ``sem_fn`` 契约**：``sem_fn`` 必须接受 ``(values, jackknife=bool)``
   两个参数；传入自定义函数时需遵守该签名。
6. **颜色循环**：所有组按 ``label`` 在 dict 中的插入顺序编号，图例位置默认
   ``upper right``；若需要无标题/无坐标范围，保持 ``title=None`` / ``xlim=None`` /
   ``ylim=None`` 即可跳过相应设置。
"""
from __future__ import annotations

import os
import resource
from typing import Dict, List, Optional, Tuple

import numpy as np

# 默认画图配色（与 refer/huangcl/98_tools 一致）
DEFAULT_PLOT_COLORS = [
    "#4ba3e3",  # 1. 鲜亮浅蓝
    "#58b368",  # 2. 鲜亮草绿
    "#f29e38",  # 3. 暖橙
    "#a569bd",  # 4. 中紫
    "#2075bc",  # 5. 深蓝
    "#196f3d",  # 6. 深绿
    "#d9534f",  # 7. 砖红
    "#6c3483",  # 8. 暗紫
    "#21618c",  # 9. 藏青
    "#117864",  # 10. 深墨绿
]


def _backend():
    """延迟导入 matplotlib 并强制切换到 Agg 后端，返回 ``pyplot`` 模块。

    为什么放在函数内：PyQCD 的分析与测试可能在没有显示设备的环境运行，且
    import ``pyqcd.analysis`` 时不应触发 matplotlib 全局状态初始化。

    Returns
    -------
    module
        ``matplotlib.pyplot`` 模块对象，已设置后端为 ``"Agg"``。

    Notes
    -----
    每次画图都会调用一次；``matplotlib.use("Agg")`` 会修改全局后端设置，
    进程内后续 matplotlib 使用也会继承该设置（与本库其他模块约定一致）。
    """
    import matplotlib
    # 延迟导入并固定 Agg 后端：防止无显示环境下 backend 初始化失败
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _offsets(n: int, x_offset: float) -> np.ndarray:
    """计算多组数据横坐标的对称错位量。

    Parameters
    ----------
    n : int
        数据组数（通常为 ``len(y_data)``）。
    x_offset : float
        相邻两组中心点的偏移步长。

    Returns
    -------
    np.ndarray
        形状 ``(n,)`` 的等间距偏移数组，范围为
        ``[-(n-1)*x_offset/2, +(n-1)*x_offset/2]``；当 ``n <= 1`` 时返回
        ``zeros(1)``（仍为长度 1 的数组，供索引 0 使用）。

    Notes
    -----
    公式等价于 ``np.linspace(-(n-1)*x_offset/2, (n-1)*x_offset/2, n)``。
    对 ``n=0`` 调用方不应索引；当前实现为避免空数组返回长度 1 零数组。
    """
    if n <= 1:
        return np.zeros(1)
    return np.linspace(-(n - 1) * x_offset / 2, (n - 1) * x_offset / 2, n)


def plot_errbar(
    x: np.ndarray,
    y_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: str,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    xlim: Optional[List[float]] = None,
    ylim: Optional[List[float]] = None,
    title: Optional[str] = None,
    x_offset: float = 0.3,
    legend_loc: str = "upper right",
    figsize: Tuple[float, float] = (10, 6),
    dpi: float = 150,
    plot_colors: Optional[List[str]] = None,
    show_band: bool = False,
    band_x: Optional[np.ndarray] = None,
    band_y_down: Optional[np.ndarray] = None,
    band_y_up: Optional[np.ndarray] = None,
    band_color: str = "gray",
    band_alpha: float = 0.35,
    band_label: str = "Fit band",
):
    """绘制多组误差棒图（可选拟合误差色带）。

    Parameters
    ----------
    x : np.ndarray, shape (N,)
        共享横坐标数组；内部用 ``np.asarray(x, dtype=np.float64)`` 转换。
    y_data : dict[str, tuple[np.ndarray, np.ndarray]]
        键为图例标签，值为 ``(y_mean, y_err)``，两者应可广播到 ``(N,)``。
    save_path : str
        输出 PNG 路径；父目录须已存在。
    xlabel, ylabel : str, default "x", "y"
        横纵坐标轴标签，字号 16。
    xlim, ylim : list[float] | None, optional
        坐标轴显示范围；仅在非 ``None`` 时设置。
    title : str | None, optional
        图标题；为 ``None`` 时不设置标题。
    x_offset : float, default 0.3
        多组横坐标左右错开的半宽参数，见 ``_offsets``。
    legend_loc : str, default "upper right"
        matplotlib 图例位置字符串。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸（英寸）。
    dpi : float, default 150
        输出分辨率。
    plot_colors : list[str] | None, default None
        调色板；``None`` 时使用 ``DEFAULT_PLOT_COLORS``，按组序号取模循环。
    show_band : bool, default False
        是否绘制 ``[band_y_down, band_y_up]`` 的灰色拟合色带（zorder=1）。
    band_x, band_y_down, band_y_up : array-like | None
        ``show_band=True`` 时必须提供的横向坐标与上下界；允许标量或数组，
        由 ``fill_between`` 广播。
    band_color : str, default "gray"
        色带填充颜色。
    band_alpha : float, default 0.35
        色带透明度。
    band_label : str, default "Fit band"
        色带图例标签。

    Returns
    -------
    str
        原样返回 ``save_path``（图片已经保存并关闭 Figure）。

    Raises
    ------
    本函数不显式抛出自定义异常；若 ``show_band=True`` 而缺少带参数、
    ``y_data`` 为空导致图例/循环异常，或路径不可写，则由 matplotlib /
    numpy / 文件系统抛出。

    Notes
    -----
    实现步骤：创建 Figure/Axes；按 ``y_data`` 顺序对每组调用
    ``errorbar(x + offsets[i], y_mean, yerr=y_err, fmt="x", capsize=0)``；
    可选 ``fill_between``；设置坐标范围、标签、标题、图例；
    ``tight_layout`` 后以 ``bbox_inches="tight"`` 保存并关闭 Figure。
    所有组共用同一 ``x``，仅做平移错开；不修改输入数组。
    """
    if plot_colors is None:
        plot_colors = DEFAULT_PLOT_COLORS
    plt = _backend()

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    labels = list(y_data.keys())
    xa = np.asarray(x, dtype=np.float64)
    for i, label in enumerate(labels):
        y_mean, y_err = y_data[label]
        color = plot_colors[i % len(plot_colors)]
        # 同组数据按 _offsets 对称错开横坐标，fmt='x' 与 capsize=0 保持与参考图一致
        ax.errorbar(xa + _offsets(len(labels), x_offset)[i],
                    y_mean, yerr=y_err,
                    fmt="x", color=color, ecolor=color,
                    capsize=0, label=label)

    # 拟合色带绘制在数据点下层（zorder=1），不遮挡误差棒
    if show_band:
        ax.fill_between(band_x, band_y_down, band_y_up,
                        color=band_color, alpha=band_alpha,
                        linewidth=0, zorder=1, label=band_label)

    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.set_xlabel(xlabel, fontsize=16, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=16, labelpad=8)
    if title is not None:
        ax.set_title(title, fontsize=14, pad=12)
    ax.legend(loc=legend_loc)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_scatter(
    x: np.ndarray,
    y_data: Dict[str, np.ndarray],
    save_path: str,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    xlim: Optional[List[float]] = None,
    ylim: Optional[List[float]] = None,
    title: Optional[str] = None,
    x_offset: float = 0.3,
    legend_loc: str = "upper right",
    figsize: Tuple[float, float] = (10, 6),
    dpi: float = 150,
    plot_colors: Optional[List[str]] = None,
    show_hline: bool = False,
    hline_y: float = 1.0,
    hline_label: Optional[str] = None,
    hline_color: Optional[str] = None,
    hline_style: str = "--",
    hline_width: float = 1.5,
):
    """绘制多组散点图（可选水平参考线）。

    Parameters
    ----------
    x : np.ndarray, shape (N,)
        共享横坐标数组，内部转成 ``float64``。
    y_data : dict[str, np.ndarray]
        键为图例标签，值为长度 ``N`` 的纵坐标数组。
    save_path : str
        输出 PNG 路径；父目录须已存在。
    xlabel, ylabel : str, default "x", "y"
        横纵坐标轴标签。
    xlim, ylim : list[float] | None, optional
        坐标轴范围；非 ``None`` 时设置。
    title : str | None, optional
        图标题。
    x_offset : float, default 0.3
        多组横坐标错开参数。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸（英寸）。
    dpi : float, default 150
        分辨率。
    plot_colors : list[str] | None, default None
        调色板；``None`` 用 ``DEFAULT_PLOT_COLORS``。散点从索引 1 开始取色。
    show_hline : bool, default False
        是否绘制水平参考线。
    hline_y : float, default 1.0
        参考线纵坐标（常见用途为 ``chi2/dof = 1``）。
    hline_label : str | None, default None
        参考线图例标签。
    hline_color : str | None, default None
        参考线颜色；``None`` 时使用 ``plot_colors[0]``。
    hline_style : str, default "--"
        参考线线型。
    hline_width : float, default 1.5
        参考线线宽。

    Returns
    -------
    str
        保存路径 ``save_path``。

    Raises
    ------
    未显式校验输入；长度不匹配、空 dict 或非法路径的错误由 numpy /
    matplotlib / 文件系统抛出。

    Notes
    -----
    散点样式固定为 ``marker="x", s=40, linewidths=1.5, zorder=3``；参考线
    先画在底层。组颜色索引为 ``(i+1) % len(plot_colors)``，为参考线保留
    第 0 色。保存后关闭 Figure。
    """
    if plot_colors is None:
        plot_colors = DEFAULT_PLOT_COLORS
    plt = _backend()

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if show_hline:
        # 参考线默认取调色板第 0 色，散点数据从第 1 色开始循环
        _hline_color = hline_color if hline_color is not None else plot_colors[0]
        ax.axhline(y=hline_y, color=_hline_color, linestyle=hline_style,
                   linewidth=hline_width, label=hline_label)

    labels = list(y_data.keys())
    xa = np.asarray(x, dtype=np.float64)
    for i, label in enumerate(labels):
        color = plot_colors[(i + 1) % len(plot_colors)]
        # 多组散点同样横坐标错开，标记为 x、zorder=3 置于参考线之上
        ax.scatter(xa + _offsets(len(labels), x_offset)[i], y_data[label],
                   marker="x", color=color, s=40,
                   linewidths=1.5, label=label, zorder=3)

    if xlim is not None:
        ax.set_xlim(xlim[0], xlim[1])
    if ylim is not None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.set_xlabel(xlabel, fontsize=16, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=16, labelpad=8)
    if title is not None:
        ax.set_title(title, fontsize=14, pad=12)
    ax.legend(loc=legend_loc)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_hist(
    data_dict: Dict[str, np.ndarray],
    save_path: str,
    *,
    xlabel: str = "value",
    ylabel: str = "frequency",
    title: Optional[str] = None,
    jackknife: bool = False,
    figsize: Tuple[float, float] = (10, 6),
    dpi: float = 150,
    plot_colors: Optional[List[str]] = None,
    sem_fn=None,
):
    """绘制多组一维样本直方图，并在图例中标注 ``mean(sem)``。

    Parameters
    ----------
    data_dict : dict[str, np.ndarray]
        键为组标签，值为一维样本数组（通常为 Nsample 重采样结果）。
    save_path : str
        输出 PNG 路径；父目录须已存在。
    xlabel, ylabel : str, default "value", "frequency"
        横纵坐标轴标签。
    title : str | None, optional
        图标题；``None`` 时不设置。
    jackknife : bool, default False
        传给 ``sem_fn`` 的开关，表示是否按 jackknife 重采样尺度计算标准误。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸。
    dpi : float, default 150
        分辨率。
    plot_colors : list[str] | None, default None
        调色板；``None`` 时使用 ``DEFAULT_PLOT_COLORS``。
    sem_fn : callable | None, default None
        标准误函数，签名须为 ``sem_fn(values, jackknife=bool)``；``None`` 时
        延迟导入 ``pyqcd.analysis._disconnected.sem``。

    Returns
    -------
    str
        保存路径 ``save_path``。

    Raises
    ------
    未显式捕获异常；空 ``data_dict``（``min``/``max`` 无输入）、长度为零的
    样本（分箱数/统计问题）或不可写路径会由 numpy/matplotlib/文件系统抛出。

    Notes
    -----
    1. 所有组共用横轴范围：先汇总全部样本的 min/max，外扩 15% 边距
       （若所有值完全相同则边距为 0.5）；分箱数取
       ``int(np.sqrt(len(第一组样本)))``。
    2. 每组以 ``alpha=0.35, edgecolor=同色, linewidth=0.8`` 叠加绘制。
    3. 标题仅写 ``title``（若有），图例固定右上角、字号 10；保存后关闭。
    4. 与 ``plot_errbar`` 不同，本函数不返回汇总数值，仅返回路径。
    """
    from ._disconnected import sem
    if sem_fn is None:
        sem_fn = sem
    if plot_colors is None:
        plot_colors = DEFAULT_PLOT_COLORS
    plt = _backend()

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    all_vals = [np.asarray(v, dtype=np.float64) for v in data_dict.values()]
    # 各组统一用同一 sem_fn/jackknife 设置求 mean±sem，用于图例文字
    summaries = [(v.mean(), sem_fn(v, jackknife=jackknife)) for v in all_vals]

    # 所有组共享 x 范围与分箱数，便于直接比较不同方向/窗口的分布
    vmin = min(v.min() for v in all_vals)
    vmax = max(v.max() for v in all_vals)
    margin = (vmax - vmin) * 0.15 if vmax > vmin else 0.5
    x_range = (vmin - margin, vmax + margin)
    n_bins = int(np.sqrt(len(all_vals[0])))

    for i, (label, vals) in enumerate(data_dict.items()):
        color = plot_colors[i % len(plot_colors)]
        _mean, _sem = summaries[i]
        # 图例格式 mean(sem)，3 位有效数字
        label_text = f"{label} {_mean:.3g}({_sem:.3g})"
        ax.hist(vals, bins=n_bins, range=x_range,
                color=color, alpha=0.35, edgecolor=color,
                linewidth=0.8, label=label_text)

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    if title is not None:
        ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ============================================================
# 单组/多组封装（03_ana_ratio / 03_bare_matrix 调用方契约）
# ============================================================

def plot_single_errbar(x, y, yerr, save_path, *,
                       xlabel="x", ylabel="y", xlim=None, ylim=None,
                       title=None, label="data", legend_loc="upper right",
                       figsize=(6.4, 4.8), dpi=150):
    """单组误差棒图便捷封装（例如 c0 / dE vs z）。

    Parameters
    ----------
    x, y, yerr : array-like
        横坐标、中心值与误差；内部将 ``x`` 转为 ``float64``，再以
        ``{label: (y, yerr)}`` 调 ``plot_errbar``。
    save_path : str
        输出路径。
    xlabel, ylabel : str, default "x", "y"
        坐标轴标签。
    xlim, ylim : list[float] | None, optional
        坐标范围。
    title : str | None, optional
        标题。
    label : str, default "data"
        图例标签。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (6.4, 4.8)
        画布尺寸。
    dpi : float, default 150
        分辨率。

    Returns
    -------
    str
        ``save_path``。

    Notes
    -----
    等价于 ``plot_errbar(np.asarray(x, float64), {label: (y, yerr)}, ...)``，
    使用默认配色且不绘制色带。
    """
    return plot_errbar(np.asarray(x, dtype=np.float64),
                       {label: (y, yerr)}, save_path,
                       xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim,
                       title=title, legend_loc=legend_loc,
                       figsize=figsize, dpi=dpi)


def plot_single_chi2(x, y, save_path, *,
                     xlabel="x", ylabel="chi2/dof", xlim=None, ylim=(0, 2),
                     title=None, label="chi2/dof", legend_loc="upper right",
                     figsize=(6.4, 4.8), dpi=150):
    """单组 ``chi2/dof`` 散点图便捷封装，自动带 ``y=1`` 水平参考线。

    Parameters
    ----------
    x, y : array-like
        横坐标与 ``chi2/dof`` 均值；内部 ``x`` 转 ``float64``。
    save_path : str
        输出路径。
    xlabel, ylabel : str, default "x", "chi2/dof"
        坐标轴标签。
    xlim : list[float] | None, optional
        横轴范围。
    ylim : list[float], default (0, 2)
        纵轴范围。
    title : str | None, optional
        标题。
    label : str, default "chi2/dof"
        数据图例标签。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (6.4, 4.8)
        画布尺寸。
    dpi : float, default 150
        分辨率。

    Returns
    -------
    str
        ``save_path``。

    Notes
    -----
    调用 ``plot_scatter(..., show_hline=True, hline_y=1.0,
    hline_label="chi2/dof = 1")``；参考线默认用调色板第 0 色，数据点用第 1 色。
    """
    return plot_scatter(np.asarray(x, dtype=np.float64), {label: y}, save_path,
                        xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim,
                        title=title, legend_loc=legend_loc,
                        figsize=figsize, dpi=dpi,
                        show_hline=True, hline_y=1.0, hline_label="chi2/dof = 1")


def plot_multi_errbars(x, y_data, save_path, *,
                       xlabel="x", ylabel="y", xlim=None, ylim=None,
                       title=None, x_offset=0.3, legend_loc="upper right",
                       figsize=(10, 6), dpi=150):
    """多组误差棒对比图便捷封装。

    Parameters
    ----------
    x : array-like
        共享横坐标，内部转换为 ``float64``。
    y_data : dict[str, tuple[array-like, array-like]]
        ``{label: (mean, err)}`` 多组误差棒数据。
    save_path : str
        输出路径。
    xlabel, ylabel : str, default "x", "y"
        坐标轴标签。
    xlim, ylim : list[float] | None, optional
        坐标范围。
    title : str | None, optional
        标题。
    x_offset : float, default 0.3
        组间横坐标错开参数。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸。
    dpi : float, default 150
        分辨率。

    Returns
    -------
    str
        ``save_path``。

    Notes
    -----
    直接委托 ``plot_errbar``；新写入的 ``np.asarray(x, float64)`` 不改动
    调用方原数组。
    """
    return plot_errbar(np.asarray(x, dtype=np.float64), y_data, save_path,
                       xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim,
                       title=title, x_offset=x_offset, legend_loc=legend_loc,
                       figsize=figsize, dpi=dpi)


def plot_multi_chi2(x, y_data, save_path, *,
                    xlabel="x", ylabel="chi2/dof", xlim=None, ylim=(0, 2),
                    title=None, x_offset=0.3, legend_loc="upper right",
                    figsize=(10, 6), dpi=150):
    """多组 ``chi2/dof`` 对比散点图便捷封装。

    Parameters
    ----------
    x : array-like
        共享横坐标。
    y_data : dict[str, array-like]
        ``{label: chi2_dof_array}``。
    save_path : str
        输出路径。
    xlabel, ylabel : str, default "x", "chi2/dof"
        坐标轴标签。
    xlim : list[float] | None, optional
        横轴范围。
    ylim : list[float], default (0, 2)
        纵轴范围。
    title : str | None, optional
        标题。
    x_offset : float, default 0.3
        错开步长。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸。
    dpi : float, default 150
        分辨率。

    Returns
    -------
    str
        ``save_path``。

    Notes
    -----
    委托 ``plot_scatter`` 并启用 ``y=1`` 参考线（标签固定
    ``"chi2/dof = 1"``）。
    """
    return plot_scatter(np.asarray(x, dtype=np.float64), y_data, save_path,
                        xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim,
                        title=title, x_offset=x_offset, legend_loc=legend_loc,
                        figsize=figsize, dpi=dpi,
                        show_hline=True, hline_y=1.0, hline_label="chi2/dof = 1")


def plot_multi_scatter(x, y_data, save_path, *,
                       xlabel="x", ylabel="y", xlim=None, ylim=None,
                       title=None, x_offset=0.3, legend_loc="upper right",
                       figsize=(10, 6), dpi=150):
    """多组散点对比图便捷封装（不含水平参考线）。

    Parameters
    ----------
    x : array-like
        共享横坐标。
    y_data : dict[str, array-like]
        ``{label: y_array}``，各数组应为同一长度。
    save_path : str
        输出路径。
    xlabel, ylabel : str, default "x", "y"
        坐标轴标签。
    xlim, ylim : list[float] | None, optional
        坐标范围。
    title : str | None, optional
        标题。
    x_offset : float, default 0.3
        组间错开参数。
    legend_loc : str, default "upper right"
        图例位置。
    figsize : tuple[float, float], default (10, 6)
        画布尺寸。
    dpi : float, default 150
        分辨率。

    Returns
    -------
    str
        ``save_path``。

    Notes
    -----
    委托 ``plot_scatter``；``show_hline`` 保持默认 ``False``。
    """
    return plot_scatter(np.asarray(x, dtype=np.float64), y_data, save_path,
                        xlabel=xlabel, ylabel=ylabel, xlim=xlim, ylim=ylim,
                        title=title, x_offset=x_offset, legend_loc=legend_loc,
                        figsize=figsize, dpi=dpi)


def get_peak_memory_gb() -> float:
    """读取当前进程从启动以来的峰值常驻内存。

    Returns
    -------
    float
        ``resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2``。
        在 Linux 上 ``ru_maxrss`` 单位是 KiB，因此该数值实际为 GiB；上游
        日志/测试沿用 ``Peak Memory: X GB`` 的显示文案。

    Notes
    -----
    仅查询 ``RUSAGE_SELF``，不含子进程；不重置峰值。该函数依赖
    ``resource`` 标准库（POSIX/Linux 环境）。工作流在保存中间大数组后调用
    它打印内存峰值，便于评估 ``_ratio2pt`` 的 C3 大广播等热点。
    """
    # Linux 下 ru_maxrss 为 KiB，除以 1024^2 得到 GiB 数值（日志仍标 GB）
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss / (1024 ** 2)
