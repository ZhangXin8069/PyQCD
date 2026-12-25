"""03_ana_ratio：02_ratio 输出的纯画图步骤（`pyqcd.analysis._ana_ratio`）
========================================================================

一、模块定位
------------
本模块独立实现参考脚本 ``refer/huangcl/03_ana_ratio/code.py`` 的
``03_ana_ratio`` 步骤：**只读取** ``02_ratio`` 已保存的 ratio 数据与逐 z 拟合
结果（``ratio_*.npy`` 与 ``0_fit_data.npz``），不重新计算物理量，仅生成
单窗口图、多窗口对比图与不带拟合色带的整体 ratio 图。所有统计基元
（``sem``）与图表函数（``_plots``）复用 ``pyqcd.analysis`` 内部实现。

二、数据约定与绘图公式
----------------------
* **ratio 数组**：形状 ``(Nsample, dt, dtau, Nz)``（实数），由
  ``02_ratio``（``_ratio2pt.run_ratio2pt``）产生；文件名
  ``ratio_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}.npy``，位于
  ``<ratio_dir>/<conf_short>/`` 下。
* **拟合结果**：位于
  ``<ratio_dir>/<conf_short>/fit_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}_tsep{start}_{end}_nex{nex}/0_fit_data.npz``；
  ``load_fit_result`` 只取其中 ``c0``、``c1``、``dE``、``chi2`` 四个数组，形状
  均为 ``(Nsample, Nz)``（``chi2`` 保存的已是 ``chi2/dof``）。其余状态/元数据
  键（如 ``fit_status_by_z``）在本模块中不读取。
* **均值与误差**：``ratio_mean = ratio.mean(0)``、``ratio_err = sem(ratio,
  params.jack)``（对样本轴求均值/标准误）。c0 等参数误差同样用
  ``sem(data, params.jack)[z]`` 计算，图中以误差棒展示。
* **横坐标**：对每个 ``tsep=dt``，取 ``tau_vals = 0..dt``，画图横坐标为
  ``x_vals = tau_vals - dt/2``（即 ``t_ins - t_sep/2``），使不同 ``dt`` 的
  曲线以中点对齐；数据点为 ``fmt="x"`` 无端帽误差棒。
* **c0 色带**：灰色填充带为 ``c0_mean ± c0_err``，横向覆盖
  ``params.ratio_xlim``（默认 ``[-7, 7]``），透明度 0.35、zorder=1 置于
  数据点下层。
* **z 切片纵轴范围**：``AnaRatioParams.ratio_z_ylim`` 是
  ``[(z, ylim), ...]`` 列表，默认覆盖 z=0/4/8/12/16/20 的物理可读范围；
  该列表同时决定单窗口图与 nofit 图要生成哪些 z 的图片。
* **图型样式**：全部画图使用 matplotlib Agg 后端（在 ``_plots`` 中延迟导入并
  设置），保存后关闭 Figure；本模块自身生成 `plot_ratio_one_z` 与 nofit 图时
  也显式 ``matplotlib.use("Agg")``。所有图返回保存路径的 ``str``/列表。

三、公开 API 一览
-----------------
* ``AnaRatioParams``：03_ana_ratio 参数 dataclass（系综/动量/样本数/尺寸/
  ``jack``/dt 列表/坐标范围/z 抽样步长）；属性 ``zval`` 返回
  ``np.arange(Nx)``。
* ``ratio_file_name(Pz, Nsample, dt_max)``：02_ratio ratio 文件名契约。
* ``fit_dir_name(Pz, Nsample, dt_max, fitpa, tag="fit")``：拟合目录名契约。
* ``load_ratio(ratio_dir, conf_short, Pz, Nsample, dt_max)``：读取 ratio 数组。
* ``load_fit_result(ratio_dir, conf_short, Pz, Nsample, dt_max, fitpa)``：读取
  拟合结果中的四组核心数组。
* ``plot_ratio_one_z(ratio_mean, ratio_err, c0_mean, c0_err, z, _ylim,
  save_path, params, fitpa, colors=None)``：单 z 的 ratio 散点图 + Fit c0 色带。
* ``plot_all(ratio_dir, pic_dir, params, fitpa_list, plot_mode=1,
  verbose=True)``：03_ana_ratio 顶层画图入口。

四、数据流与上下游
------------------
* **上游**：``_ratio2pt.run_ratio2pt``（02_ratio）产出 ratio 与拟合 NPZ；
  本模块为只读消费者，不修改输入文件。
* **下游**：调用 ``._disconnected.sem`` 以及 ``._plots`` 的
  ``plot_single_errbar`` / ``plot_single_chi2`` / ``plot_multi_errbars`` /
  ``plot_multi_chi2`` / ``DEFAULT_PLOT_COLORS``。
* **产物布局**（``pic_dir`` 由调用方指定并自动创建）：
  * ``plot_mode == 1`` 时，对每个拟合窗口在
    ``<pic_dir>/tsep{start}_{end}_nex{nex}/`` 下输出
    ``ratio_z{z}.png``（params.ratio_z_ylim 中的每个 z）、``c0.png``、
    ``dE.png``、``chi2.png``；
  * 对比图固定输出 ``<pic_dir>/cmp_c0.png``、``cmp_dE.png``、``cmp_chi2.png``；
  * 整体无拟合图对每个 z（params.ratio_z_ylim）输出
    ``<pic_dir>/ratio_z{z}_nofit.png``。
* **下游调用方**：``data/from-logs/logs/test0_anaratio`` 回归测试、
  ``pyqcd.testing`` 的 ``_ana_ratio`` 相关契约，以及人工分析复现脚本。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis._ana_ratio import AnaRatioParams, plot_all
    from pyqcd.analysis._fitter import FitParams

    params = AnaRatioParams(
        conf_short="my_ens", Pz=2, Nsample=20, dt_max=12, Nx=24,
        jack=True, dt_list=list(range(5, 14)),
    )
    fitpa = FitParams(p0={"c0": 0.5, "c1": 0.5, "dE": 0.5},
                      dt_start=6, dt_end=10, nex=1)
    saved = plot_all(
        ratio_dir="out_root", pic_dir="out_root/my_ens/pics",
        params=params, fitpa_list=[fitpa], plot_mode=1, verbose=True,
    )
    print(len(saved), saved[0])

六、注意事项、边界与兼容约定
----------------------------
1. **``plot_mode`` 实际语义**：当前实现只有 Part 1（单窗口
   ``ratio_z{z}.png`` / ``c0.png`` / ``dE.png`` / ``chi2.png``）受
   ``if plot_mode == 1:`` 保护；Part 2（``cmp_*.png``）与 Part 3
   （``ratio_z{z}_nofit.png``）无论 ``plot_mode`` 为何都会执行。模块顶部旧
   说明中的“plot_mode=2 只画对比图”与实际代码不一致，调用方若需严格只画
   对比图请自行控制或仅传入空 dt 列表/裁剪结果（不要修改本模块代码约定）。
2. **单窗口 dt 过滤**：``plot_ratio_one_z`` 在循环中计算
   ``dt_list_fit = [dt for dt in params.dt_list if dt <= fitpa.dt_end]``，
   因此不会读取超过拟合最大 ``dt_end`` 的 ratio 列；Part 3 的 nofit 图则
   使用完整 ``params.dt_list``。
3. **拟合状态不参与画图门控**：本模块的旧版画图路径不做
   ``fit_status``/可辨识性检查，也不过滤非有限值；若 ``0_fit_data.npz``
   中参数为 NaN，图中将直接显示 NaN/空误差棒。新版带状态门的同类逻辑位于
   ``_ratio2pt.plot_ratio_fits``，二者不要混淆。
4. **标题字段**：标题中同时显示 ``Nconf={params.Nsample}`` 与
   ``Nsample={params.Nsample}``（dataclass 只有 ``Nsample`` 字段），这是
   兼容参考脚本/既有图的展示约定；不要据此推断实际组态数。
5. **对比图数据抽样**：``cmp_z_vals = np.arange(0, params.Nx, params.z_step)``
   按 ``z_step=3`` 抽样；``c0``/``dE`` 对比使用均值±sem，``chi2`` 对比只画
   均值散点并沿用 ``plot_multi_chi2`` 默认的 ``ylim=(0,2)``（未显式传入
   ``params.cmp_ylim["chi2"]``）。
6. **文件缺失与错误**：``load_ratio`` / ``load_fit_result`` 先检查路径存在，
   缺失时抛 ``FileNotFoundError``；``np.load`` 读入错误或数组形状不符则由
   numpy/绘图函数抛出。``plot_all`` 用 ``os.makedirs(pic_dir,
   exist_ok=True)`` 创建输出根目录及各窗口子目录。
7. **兼容导入别名**：在 ``pyqcd.analysis.__init__`` 中本模块的 ``load_ratio``
   以 ``ana_load_ratio`` 导出，``plot_all`` 以 ``ana_ratio_plot_all`` 导出，
   避免与 ``_ana_3dir.load_ratio`` 冲突。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ._disconnected import sem
from ._plots import (DEFAULT_PLOT_COLORS, plot_multi_chi2, plot_multi_errbars,
                     plot_single_chi2, plot_single_errbar)


@dataclass
class AnaRatioParams:
    """03_ana_ratio 纯画图步骤的参数集合（``@dataclass``）。

    所有字段在创建后由调用方按系综/02_ratio 产物填入；除 ``zval`` 属性外
    不包含方法，也不读取磁盘。

    Attributes
    ----------
    conf_short : str
        系综短标识，用于拼输入子目录 ``<ratio_dir>/<conf_short>/...``。
    Pz : int
        动量大小，用于 ratio 文件名与标题。
    Nsample : int
        重采样样本数，用于文件名契约与 ``sem``/标题展示。
    dt_max : int
        ratio 时间轴长度上限，用于文件名契约。
    Nx : int
        空间尺寸/z 方向长度，决定 ``zval`` 横坐标范围与对比抽样上界。
    jack : bool
        是否按 jackknife 语义调用 ``sem``（True 时误差因子按 jackknife 处理）。
    dt_list : list[int], default ``list(range(5, 14))``
        要叠加绘制的 ``t_sep`` 列表。
    ratio_xlim : list[float], default ``[-7, 7]``
        ratio 图的横轴范围 ``t_ins - t_sep/2``。
    ratio_z_ylim : list[tuple[int, list[float]]], default 见源码
        ``(z, ylim)`` 列表；决定单窗口 ratio_z{z}.png 与 nofit 图生成哪些 z
        及各自纵轴范围。
    zval_xlim : list[float], default ``[-1, 24]``
        ``c0/dE/chi2 vs z`` 图的横轴范围。
    c0_ylim : list[float], default ``[-0.2, 1.0]``
        单窗口 ``c0.png`` 的纵轴范围。
    cmp_ylim : dict, default ``{"c0": [-0.2, 0.8], "dE": [0.5, 1.8],
        "chi2": [0, 2]}``
        对比图中 c0/dE 的纵轴范围（chi2 对比图实际未传该值，见模块 Notes）。
    z_step : int, default 3
        对比图对 z 抽样的步长。

    Notes
    -----
    本类没有校验逻辑；``ratio_z_ylim`` 的每个元素必须可解包为
    ``(z, ylim)``，否则 ``plot_all`` 循环会抛 ``TypeError``/``ValueError``。
    """

    conf_short: str
    Pz: int
    Nsample: int
    dt_max: int
    Nx: int
    jack: bool
    dt_list: list = field(default_factory=lambda: list(range(5, 14)))
    ratio_xlim: list = field(default_factory=lambda: [-7, 7])
    ratio_z_ylim: list = field(default_factory=lambda: [
        (0, [-0.1, 0.8]), (4, [-0.1, 0.6]), (8, [-0.1, 0.4]),
        (12, [-0.3, 0.2]), (16, [-0.3, 0.2]), (20, [-0.3, 0.2]),
    ])
    zval_xlim: list = field(default_factory=lambda: [-1, 24])
    c0_ylim: list = field(default_factory=lambda: [-0.2, 1.0])
    cmp_ylim: dict = field(default_factory=lambda: {
        "c0": [-0.2, 0.8], "dE": [0.5, 1.8], "chi2": [0, 2]})
    z_step: int = 3

    @property
    def zval(self) -> np.ndarray:
        """返回 ``c0/dE/chi2 vs z`` 图的横坐标数组 ``np.arange(Nx)``。

        Returns
        -------
        np.ndarray, shape (Nx,), dtype int
            从 0 到 ``Nx-1`` 的整数 z 坐标。

        Notes
        -----
        属性每次访问都新建数组；仅用于画图，不依赖样本轴。
        """
        return np.arange(self.Nx)


def ratio_file_name(Pz, Nsample, dt_max) -> str:
    """返回 02_ratio 输出 ratio 文件名（读端契约）。

    Parameters
    ----------
    Pz : int
        动量大小。
    Nsample : int
        重采样样本数。
    dt_max : int
        ``t_sep`` 最大长度。

    Returns
    -------
    str
        形如 ``"ratio_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}.npy"`` 的文件名。

    Notes
    -----
    必须与 ``_ratio2pt.ratio_file_name`` 的命名完全一致，否则
    ``load_ratio`` 会找不到 02_ratio 产物。
    """
    return f"ratio_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}.npy"


def fit_dir_name(Pz, Nsample, dt_max, fitpa, tag="fit") -> str:
    """返回 02_ratio 拟合结果子目录名（读端契约）。

    Parameters
    ----------
    Pz : int
        动量大小。
    Nsample : int
        重采样样本数。
    dt_max : int
        ratio 时间轴长度。
    fitpa : FitParams
        拟合参数对象，读取 ``dt_start``、``dt_end``、``nex``。
    tag : str, default "fit"
        目录前缀标签。

    Returns
    -------
    str
        ``"{tag}_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}_tsep{dt_start}_{dt_end}
        _nex{nex}"``。

    Notes
    -----
    必须与 ``_ratio2pt.fit_dir_name`` 一致；``fitpa`` 需具备这三个属性，
    本函数不做类型校验。
    """
    return (f"{tag}_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}"
            f"_tsep{fitpa.dt_start}_{fitpa.dt_end}_nex{fitpa.nex}")


def load_ratio(ratio_dir: str, conf_short: str, Pz: int, Nsample: int,
               dt_max: int) -> np.ndarray:
    """从 02_ratio 输出目录读取 ratio 数组。

    Parameters
    ----------
    ratio_dir : str
        02_ratio 的输出根目录（其下为 ``<conf_short>/``）。
    conf_short : str
        系综短标识。
    Pz : int
        动量大小。
    Nsample : int
        重采样样本数。
    dt_max : int
        ``dt`` 轴长度。

    Returns
    -------
    np.ndarray, shape (Nsample, dt, dtau, Nz)
        读取的 ratio 数组（通常为 float64）。

    Raises
    ------
    FileNotFoundError
        目标路径不存在时抛出，消息包含完整路径。

    Notes
    -----
    路径由 ``ratio_file_name(Pz, Nsample, dt_max)`` 拼出；本函数只读，
    不校验数组形状与参数是否一致。
    """
    path = os.path.join(ratio_dir, conf_short, ratio_file_name(Pz, Nsample, dt_max))
    if not os.path.exists(path):
        raise FileNotFoundError(f"ratio file not found: {path}")
    return np.load(path)


def load_fit_result(ratio_dir: str, conf_short: str, Pz: int, Nsample: int,
                    dt_max: int, fitpa):
    """读取 02_ratio 的拟合结果 NPZ，并抽取四个画图需要的数组。

    Parameters
    ----------
    ratio_dir : str
        02_ratio 输出根目录。
    conf_short : str
        系综短标识。
    Pz : int
        动量大小。
    Nsample : int
        重采样样本数。
    dt_max : int
        ``dt`` 轴长度。
    fitpa : FitParams
        拟合参数，用于生成拟合目录名。

    Returns
    -------
    dict[str, np.ndarray]
        仅包含 ``{"c0", "c1", "dE", "chi2"}`` 四个键，各数组形状通常为
        ``(Nsample, Nx)``；其中 ``chi2`` 为每个样本的 ``chi2/dof``。

    Raises
    ------
    FileNotFoundError
        ``0_fit_data.npz`` 不存在时抛出。
    KeyError
        NPZ 缺少上述任一键时由下标访问抛出。

    Notes
    -----
    1. 显式丢弃 npz 中的状态/秩等元数据键（与 ``_ratio2pt`` 新版画图读取
       路径不同）。
    2. 读取使用 ``np.load(path)`` 返回的 NpzFile，未显式 ``with`` 关闭；
       键在返回前即被取出为数组。
    """
    path = os.path.join(ratio_dir, conf_short,
                        fit_dir_name(Pz, Nsample, dt_max, fitpa),
                        "0_fit_data.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"fit file not found: {path}")
    fit_npz = np.load(path)
    return {"c0": fit_npz["c0"], "c1": fit_npz["c1"],
            "dE": fit_npz["dE"], "chi2": fit_npz["chi2"]}


def plot_ratio_one_z(ratio_mean, ratio_err, c0_mean, c0_err, z, _ylim,
                     save_path, params: AnaRatioParams, fitpa,
                     colors=None):
    """绘制单个 z 的 ratio 散点图（多 dt 叠加），叠加 Fit c0 灰色误差带。

    Parameters
    ----------
    ratio_mean : np.ndarray, shape (dt, dtau)
        ratio 沿样本轴的均值切片（调用方传入 ``ratio_mean[:, :, z]``）。
    ratio_err : np.ndarray, shape (dt, dtau)
        ratio 对应标准误切片（调用方传入 ``ratio_err[:, :, z]``）。
    c0_mean : float
        该 z 的 c0 样本均值。
    c0_err : float
        该 z 的 c0 标准误（由 ``sem(c0[:, z], jack)`` 得到）。
    z : int
        当前 z 坐标，用于标题。
    _ylim : list[float] | None
        纵轴范围；为 ``None`` 时保持 matplotlib 自动范围。
    save_path : str
        输出 PNG 路径。
    params : AnaRatioParams
        绘图参数：``dt_list``、``ratio_xlim``、``Pz``、``Nsample``。
    fitpa : FitParams
        拟合窗口参数；``dt_max_fit = fitpa.dt_end`` 用于过滤 dt。
    colors : list[str] | None, default None
        调色板；``None`` 时用 ``DEFAULT_PLOT_COLORS``。

    Returns
    -------
    str
        保存路径 ``save_path``。

    Raises
    ------
    本函数不显式抛异常；若 ``ratio_mean`` 索引超界、``dt_list`` 含非法值或
    路径不可写，由 numpy/matplotlib/文件系统抛出。

    Notes
    -----
    * 只绘制 ``params.dt_list`` 中 ``dt <= fitpa.dt_end`` 的曲线；每条曲线
      横坐标为 ``tau - dt/2``，误差棒样式 ``fmt="x", capsize=0``。
    * 灰色 Fit c0 带横跨 ``params.ratio_xlim``，高度为
      ``[c0_mean-c0_err, c0_mean+c0_err]``，图例标签固定 ``"Fit c0"``。
    * 标题格式 ``Unpolarized, Pz=..., z=..., Nconf=..., Nsample=...
      fit: tsep=[...], nex=...``，其中 ``Nconf`` 与 ``Nsample`` 都取自
      ``params.Nsample``。
    * 保存参数 ``bbox_inches="tight"``；保存后关闭 Figure。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if colors is None:
        colors = DEFAULT_PLOT_COLORS

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    dt_max_fit = fitpa.dt_end
    dt_list_fit = [dt for dt in params.dt_list if dt <= dt_max_fit]
    for i, dt in enumerate(dt_list_fit):
        tau_vals = np.arange(0, dt + 1)
        x_vals = tau_vals - dt / 2.0
        color = colors[i % len(colors)]
        ax.errorbar(x_vals, ratio_mean[dt, tau_vals],
                    yerr=ratio_err[dt, tau_vals],
                    fmt="x", color=color, ecolor=color,
                    capsize=0, markeredgewidth=1.8,
                    linewidth=1.2, zorder=3, label=f"tsep={dt}")

    x_band = np.array(params.ratio_xlim)
    ax.fill_between(x_band, [c0_mean - c0_err, c0_mean - c0_err],
                    [c0_mean + c0_err, c0_mean + c0_err],
                    color="gray", alpha=0.35, linewidth=0,
                    zorder=1, label="Fit c0")

    if _ylim is not None:
        ax.set_ylim(_ylim[0], _ylim[1])
    ax.set_xlim(params.ratio_xlim[0], params.ratio_xlim[1])
    ax.set_xlabel("t_ins - t_sep/2", fontsize=16, labelpad=8)
    ax.set_ylabel("C3 / C2", fontsize=16, labelpad=8)
    ax.set_title(
        f"Unpolarized, Pz={params.Pz}, z={z}, Nconf={params.Nsample}, "
        f"Nsample={params.Nsample}\n"
        f"fit: tsep=[{fitpa.dt_start},{fitpa.dt_end}], nex={fitpa.nex}",
        fontsize=13, pad=12)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_all(ratio_dir: str, pic_dir: str, params: AnaRatioParams,
             fitpa_list, plot_mode: int = 1, verbose=True) -> list:
    """03_ana_ratio 全量画图入口。

    Parameters
    ----------
    ratio_dir : str
        02_ratio 输出根目录，用于读取 ratio 与各拟合 NPZ。
    pic_dir : str
        图片输出根目录；不存在时自动创建。
    params : AnaRatioParams
        绘图参数（含系综/动量/样本数/坐标范围/z 列表等）。
    fitpa_list : list[FitParams]
        多个拟合窗口；Part 1 每个窗口生成一整组图，Part 2 把所有窗口叠加
        对比。
    plot_mode : int, default 1
        兼容参数：仅为 1 时执行 Part 1（单窗口逐 z ratio 大图与 c0/dE/chi2
        图）；Part 2/Part 3 在当前实现中无条件执行（见 Notes）。
    verbose : bool, default True
        结束时打印生成图片数量与输出目录。

    Returns
    -------
    list[str]
        所有新保存图片的绝对/拼接路径（按生成顺序），包括 Part 1 的单窗口
        图、Part 2 的 ``cmp_*.png``、Part 3 的 ``ratio_z*_nofit.png``。

    Raises
    ------
    FileNotFoundError
        任一 ratio 或拟合 NPZ 缺失（来自 ``load_ratio`` /
        ``load_fit_result``）。
    KeyError / ValueError
        NPZ 字段缺失、数组形状不匹配或 ``ratio_z_ylim`` 项不可解包时抛出。

    Notes
    -----
    执行流程：
    1. 读取 ratio，计算 ``ratio_mean = ratio.mean(0)`` 与
       ``ratio_err = sem(ratio, params.jack)``；
    2. 遍历 ``fitpa_list`` 读取每个窗口的 ``c0/dE/chi2``，构建
       ``all_results`` 列表（元素含 ``fitpa`` 及三个数组）；
    3. **Part 1**（仅 ``plot_mode == 1``）：对每个窗口在
       ``<pic_dir>/tsep{dt_start}_{dt_end}_nex{nex}/`` 下：
       * 对 ``params.ratio_z_ylim`` 的每一项 ``(z, _ylim)`` 调
         ``plot_ratio_one_z``，输出 ``ratio_z{z}.png``；
       * 输出 ``c0.png``（``plot_single_errbar``，x 为 ``params.zval``，
         ylim=``params.c0_ylim``）、``dE.png``（ylim 取
         ``params.cmp_ylim.get("dE")``）、``chi2.png``
         （``plot_single_chi2``，默认 ylim）。
    4. **Part 2**（始终执行）：``cmp_z_vals = np.arange(0, Nx, z_step)``；
       对 ``c0``/``dE``/``chi2`` 分别构造各组标签
       ``tsep={start}~{end}, nex={nex}``；``c0``/``dE`` 用 plot_multi_errbars
       （ylim 取 ``params.cmp_ylim.get(qty)``），``chi2`` 用 plot_multi_chi2
       （未传入 cmp_ylim["chi2"]），保存 ``cmp_{qty}.png``。
    5. **Part 3**（始终执行）：对 ``params.ratio_z_ylim`` 每个 z 画
       ``params.dt_list`` 全部 dt 的 ratio（不带拟合色带），保存
       ``ratio_z{z}_nofit.png``。
    * 所有图片使用 Agg 后端；本函数不读取/不检查拟合状态，NaN 会直接进入
      绘图。
    """
    saved = []
    os.makedirs(pic_dir, exist_ok=True)

    ratio = load_ratio(ratio_dir, params.conf_short, params.Pz,
                       params.Nsample, params.dt_max)
    ratio_mean = ratio.mean(0)
    ratio_err = sem(ratio, params.jack)

    all_results = []
    for fitpa in fitpa_list:
        fit_result = load_fit_result(ratio_dir, params.conf_short, params.Pz,
                                     params.Nsample, params.dt_max, fitpa)
        all_results.append({"fitpa": fitpa,
                            "c0": fit_result["c0"],
                            "dE": fit_result["dE"],
                            "chi2": fit_result["chi2"]})

    # Part 1 仅在 plot_mode==1 时绘制；Part 2/Part 3 在函数后段无条件执行
    if plot_mode == 1:
        for res in all_results:
            fitpa = res["fitpa"]
            c0, dE, chi2 = res["c0"], res["dE"], res["chi2"]
            save_dir = os.path.join(
                pic_dir, f"tsep{fitpa.dt_start}_{fitpa.dt_end}_nex{fitpa.nex}")
            os.makedirs(save_dir, exist_ok=True)

            # 注意：该 z 列表由 Params.ratio_z_ylim 指定，不再按 fitpa 窗口裁剪
            # 1. 每个 z 一张 ratio 大图（含 bestfit 色带）
            for z, _ylim in params.ratio_z_ylim:
                sp = os.path.join(save_dir, f"ratio_z{z}.png")
                plot_ratio_one_z(ratio_mean[:, :, z], ratio_err[:, :, z],
                                 c0[:, z].mean(), sem(c0[:, z], params.jack),
                                 z, _ylim, sp, params, fitpa)
                saved.append(sp)

            # 2-4. c0 / dE / chi2 随 z 变化
            title = (f"Unpolarized, Pz={params.Pz}, Nconf={params.Nsample}, "
                     f"Nsample={params.Nsample}\n"
                     f"fit: tsep=[{fitpa.dt_start},{fitpa.dt_end}], "
                     f"nex={fitpa.nex}")
            sp = os.path.join(save_dir, "c0.png")
            plot_single_errbar(params.zval, c0.mean(0), sem(c0, params.jack), sp,
                               xlabel="z", ylabel="c0", ylim=params.c0_ylim,
                               xlim=params.zval_xlim, title=title, label="c0")
            saved.append(sp)
            sp = os.path.join(save_dir, "dE.png")
            plot_single_errbar(params.zval, dE.mean(0), sem(dE, params.jack), sp,
                               xlabel="z", ylabel="dE",
                               ylim=params.cmp_ylim.get("dE"),
                               xlim=params.zval_xlim, title=title, label="dE")
            saved.append(sp)
            sp = os.path.join(save_dir, "chi2.png")
            plot_single_chi2(params.zval, chi2.mean(0), sp,
                             xlabel="z", xlim=params.zval_xlim,
                             title=title, label="chi2/dof")
            saved.append(sp)

    # 多拟合窗口对比：通过相同的 cmp_z_vals 抽样 z，标签包含 tsep 窗口与 nex
    # ---- Part 2: 对比图 ----
    # 对比图仅按 z_step 抽样 z，避免多窗口误差棒过密
    cmp_z_vals = np.arange(0, params.Nx, params.z_step)
    for qty in ["c0", "dE", "chi2"]:
        y_data = {}
        for res in all_results:
            data = res[qty]
            label = (f"tsep={res['fitpa'].dt_start}~{res['fitpa'].dt_end}, "
                     f"nex={res['fitpa'].nex}")
            # chi2 对比只画均值散点（无误差棒），c0/dE 画均值±sem 误差棒
            if qty == "chi2":
                y_data[label] = data.mean(0)[cmp_z_vals]
            else:
                y_data[label] = (data.mean(0)[cmp_z_vals],
                                 sem(data, params.jack)[cmp_z_vals])
        sp = os.path.join(pic_dir, f"cmp_{qty}.png")
        title = f"Unpolarized, Pz={params.Pz}, Nconf={params.Nsample}"
        if qty == "chi2":
            plot_multi_chi2(cmp_z_vals, y_data, sp, xlabel="z",
                            xlim=params.zval_xlim, title=title)
        else:
            plot_multi_errbars(cmp_z_vals, y_data, sp, xlabel="z", ylabel=qty,
                               ylim=params.cmp_ylim.get(qty),
                               xlim=params.zval_xlim, title=title)
        saved.append(sp)

    # Part 3 对所有 dt_list 画原始 ratio（不叠加 c0 拟合色带）
    # ---- Part 3: 整体 ratio 散点图（无 bestfit 色带）----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for z, _ylim in params.ratio_z_ylim:
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        for i, dt in enumerate(params.dt_list):
            tau_vals = np.arange(0, dt + 1)
            x_vals = tau_vals - dt / 2.0
            color = DEFAULT_PLOT_COLORS[i % len(DEFAULT_PLOT_COLORS)]
            # 逐 dt 叠加误差棒，横坐标以 dt/2 居中对齐
            ax.errorbar(x_vals, ratio_mean[dt, tau_vals, z],
                        yerr=ratio_err[dt, tau_vals, z],
                        fmt="x", color=color, ecolor=color,
                        capsize=0, markeredgewidth=1.8,
                        linewidth=1.2, zorder=3, label=f"tsep={dt}")
        if _ylim is not None:
            ax.set_ylim(_ylim[0], _ylim[1])
        ax.set_xlim(params.ratio_xlim[0], params.ratio_xlim[1])
        ax.set_xlabel("t_ins - t_sep/2", fontsize=16, labelpad=8)
        ax.set_ylabel("C3 / C2", fontsize=16, labelpad=8)
        ax.set_title(
            f"Unpolarized, Pz={params.Pz}, z={z}, Nconf={params.Nsample}, "
            f"Nsample={params.Nsample}", fontsize=13, pad=12)
        ax.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        sp = os.path.join(pic_dir, f"ratio_z{z}_nofit.png")
        fig.savefig(sp, bbox_inches="tight")
        plt.close(fig)
        saved.append(sp)

    if verbose:
        print(f"plot all done, {len(saved)} images → {pic_dir}")
    return saved
