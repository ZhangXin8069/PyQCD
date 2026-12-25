"""06_FH_bare_matele：FH 变换 + 常数拟合 + 全套图（`pyqcd.analysis._fh`）
========================================================================

一、模块定位
------------
本模块独立实现参考脚本
``refer/huangcl/06_FH_bare_matele/code_FH_bare_matele.py`` 的三段式流程，
对 02_ratio 输出的六个空间方向 ratio（``pos_x``/``pos_y``/``pos_z``/
``neg_x``/``neg_y``/``neg_z``）先取平均，再做“前向求和差分”（下称 FH 变换），
随后对每个 z 用常数模型拟合，并生成多 ``nex`` 对比图、逐窗口参数图、多窗口
对比图及 bestfit 色带图。它不重新计算 02_ratio 比值，也不做三方向/色散分析。

二、物理公式、数据约定与拟合约定
--------------------------------
* **输入数据布局**：每个方向一个 ratio 文件::

      <data_root>/<conf_short>/P<P>/<dir>/ratio.npy

  ``dir`` 默认取六方向 ``FHParams.ave_dirs``；ratio 形状约定
  ``(Nsample, dt_max, dtau_max, Nz)``（02_ratio 输出为
  ``(Nsample, dt_max, dt_max, Nx)``），实际 FH 计算只读取第二轴 ``dt``、
  第三轴的前 ``dt+1`` 个 ``dtau`` 与第四轴 ``z``。ratio 为实数、无量纲。
  ``load_one_ratio`` 对缺失文件显式抛 ``FileNotFoundError``。

* **六方向平均**：``run_fh`` 阶段 1 对 ``params.ave_dirs``（默认 6 个方向）
  逐个 ``load_one_ratio`` 后用 ``np.mean(_ratios, axis=0)`` 等权平均，得到
  ``ratio_ave``。

* **FH 变换**（显式零填充前向差分，绝不能用 ``np.roll``）：设

  ``S(t) = Σ_{τ=nex}^{t-nex} R(t, τ)``（仅 ``t ≥ 2·nex`` 有定义，其余行保持 0），
  ``FH(t) = S(t) − S(t−1)``，并规定 ``S(−1)=0``。
  实现细节：
  * ``temp[:, dt]`` 对 ``dt ∈ [2·nex, dt_max−1]`` 计算
    ``ratio[:, dt, nex:dt−nex+1, :].sum(axis=1)``；
  * ``previous`` 是在 ``dt`` 轴前补一列零再右移 ``temp[:, :-1]``；
  * ``fh = temp - previous``。
  因此 ``nex=0`` 时 ``FH(0)=S(0)=R(0,0)``；``nex>0`` 时前 ``2·nex`` 行
  ``FH=0``（``t=2·nex`` 的首行等于 ``R(2·nex,nex)``）。使用 ``np.roll`` 会把
  最大 ``t_max`` 的累加回绕到第 0 行（``FH(0)`` 变成 ``−S(t_max)``，量级差
  一个 ``t_max``），本模块通过显式补零避免该问题。

* **常数拟合**：模型 ``FH(t) ≈ c0``（与 ``t`` 无关），其中
  ``fh_model(t, p) = c0·ones_like(t)``，闭式 Jacobian 只有对 ``c0`` 的
  ``ones_like(t)``。对每个 z 列、每个样本在
  ``t_vals = arange(dt_start, dt_end+1)`` 上调用
  ``fit(y_coor=fh[:, t_vals, z], x_coor=t_vals, model=fh_model,
  fitpa=model_fitpa, jackknife=False, debug=debug,
  debugNfit=debugsample)``：
  * 拟合固定使用 ``jackknife=False``（与外部无 ``jack`` 参数一致）；
  * 若调用方 ``fitpa.jacobian is None``，自动用
    ``dataclasses.replace(fitpa, jacobian=fh_model_jacobian)``；因此通常
    ``fitpa.p0`` 只应含 ``c0`` 一个键，否则解析 Jacobian 键集合与参数键集合
    不一致会触发 ``ValueError``；
  * 拟合结果中的 ``chi2`` 是 lsqfit 的 ``chi2/dof``；
  * 每个 z 的状态经 ``fit_status_from_samples`` 汇总，只有
    ``identifiable`` / ``prior_constrained`` 视为可用于汇总与画图。
  * ``debug=True`` 时只实际拟合前 ``min(debugsample, Nsample)`` 个样本
    （数组与报告汇总对应 ``Nfit`` 列；``fit_result`` 其余条目保持 NaN）。

* **状态门控与作图约定**：``_PLOT_FIT_STATUSES =
  frozenset(("identifiable", "prior_constrained"))``。画图前
  ``_valid_fit_z`` 严格检查：状态显式为以上两种之一，且参数与 ``chi2``
  字段均为二维数组、共享样本轴、形状 ``(n_sample, Nz)``、数值且逐列全有限；
  缺失/畸形/旧版 numeric-only NPZ 会记为不可用并跳过对应图（verbose 时记录
  ``skip plot`` 日志）。误差棒与色带均用 ``sem(..., jackknife=False)``
  （ddof=0 样本标准差，不做 jackknife 放大）；误差棒横坐标错开默认
  ``x_offset=0.3``，颜色由 ``_plots.DEFAULT_PLOT_COLORS`` 循环。所有时间常量
  单位为格点时间步，FH/FH 参数无量纲。

* **数据流与产物**：产物均位于
  ``<out_root>/<conf_short>/P<P>/``::

      fh/FH_nex{nex}.npy          # nex=0..nexmax 的 FH 数组 (Nsample, dt_max, Nz)
      fh/z{z}.png                 # 多 nex 叠加 FH 图（按 params.z_list）
      fit_nex{nex0}/dt{a}_{b}/report_dt{a}_{b}.txt
      fit_nex{nex0}/dt{a}_{b}/fit_dt{a}_{b}.npz
      fit_nex{nex0}/dt{a}_{b}/{参数名}.png, chi2.png   # plot_para
      fit_nex{nex0}/{参数名}.png, chi2.png             # plot_para_cmp
      bestfit/z{z}.png            # bestfit_params 的 FH + c0 色带（可选）

  其中 ``nex0=fitpa_list[0].nex``（见注意事项）。

三、公开 API 一览
-----------------
* ``FHParams``：06 参数 dataclass（系综/动量/``nexmax``/六方向列表/z 列表与
  抽样步长/坐标范围/参数纵轴范围）。
* ``load_one_ratio(data_root, conf_short, P, dir)``：读单方向 ``ratio.npy``。
* ``compute_fh(ratio, save_path, nex=0, verbose=True)``：计算 FH 变换、保存
  ``.npy`` 并返回 FH 数组。
* ``fh_model(t, p)`` / ``fh_model_jacobian(t, p)``：常数模型与闭式 Jacobian。
* ``plot_fh(all_fh, save_dir, params, c0_data=None, band_t_range=None,
  verbose=True)``：逐 z 绘制多 nex 误差棒叠加图（可选 c0 色带）。
* ``do_fit_and_report(fh, save_dir, fitpa, params, debug=False,
  debugsample=20, verbose=True)``：逐 z 拟合，写报告 txt 与 fit npz。
* ``plot_para(all_fit_result, save_dir, fitpa, params, verbose=True)``：单窗口
  参数/chi2 vs z 图。
* ``plot_para_cmp(fit_data, save_dir, params, fitpa_list, verbose=True)``：
  多窗口参数/chi2 对比图（z 按 ``z_step`` 抽样）。
* ``run_fh(data_root, out_root, params, fitpa_list, bestfit_params=None,
  parts=(1, 3), verbose=True)``：06 全链入口。
* 私有辅助：``_mapping_value``、``_status_by_z``、``_valid_fit_z``、
  ``_log_plot_skip``；模块常量 ``_PLOT_FIT_STATUSES``。

四、数据流与上下游
------------------
* **上游**：02_ratio（``_ratio2pt.run_ratio2pt``）对六个方向产生
  ``ratio.npy``；本模块只读数据根目录、写输出根目录。
* **内部依赖**：``._disconnected``（``sem``/``aggregate_fit_statuses``/
  ``fit_status_from_samples``）、``._fitter``（``FitParams``/``fit``/
  ``fit_report_lines``/``make_summary_table``）、``._plots``（``plot_errbar``/
  ``plot_scatter``）、``numpy``。
* **下游**：``data/from-logs/logs/test0_fh``（38 项断言）、``stab1`` 等
  真实数据脚本读取产物/报告并 verify；``pyqcd.testing`` 的 FH 契约测试覆盖
  ``compute_fh`` / 拟合 / 画图状态门。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis._fh import FHParams, run_fh
    from pyqcd.analysis._fitter import FitParams

    params = FHParams(conf_short="ens_a", P=2, nexmax=1, z_list=[0, 2, 4])
    fitpa = FitParams(p0={"c0": 0.5}, dt_start=3, dt_end=8, nex=1)
    result = run_fh(
        data_root="ratio_pipeline_out", out_root="fh_out",
        params=params, fitpa_list=[fitpa], parts=(1, 3), verbose=True,
    )
    print(result["saved"][:3])
    # 产物在 fh_out/ens_a/P2/ 下：fh/FH_nex1.npy、fit_nex1/dt3_8/...

六、注意事项、边界与兼容约定
----------------------------
1. **``nex`` 选择与多窗口**：``run_fh`` 在阶段 1 生成 ``nex=0..nexmax`` 的
   FH 文件，但阶段 2 只加载 ``FH_nex{fitpa_list[0].nex}.npy``，并用它拟合
   ``fitpa_list`` 中的**所有**窗口；后续 ``fitpa.nex`` 只写入报告标题/行
   （不切换 FH 数组）。若各窗口需要不同 ``nex``，请分开调用或在
   ``fitpa_list`` 中使用相同 ``nex``。``_fit_dir`` 目录名也是
   ``fit_nex{first.nex}``。
2. **``fitpa_list`` 与标签**：报告/NPZ 文件名只含 ``dt{start}_{end}``，
   ``plot_para_cmp`` 的 ``fit_data`` 也以 ``dt{start}_{end}`` 为键；若
   ``fitpa_list`` 中有相同 ``dt_start/dt_end`` 的不同窗口会相互覆盖；
   ``_tag`` 未包含 ``nex``。
3. **阶段控制**：``run_fh`` 阶段 1 受 ``parts[0] <= 1`` 保护（跳过时不会
   计算 FH 或重画 FH 图）；阶段 2 **无条件执行**（即使 ``parts[0]>2`` 也会
   加载 ``FH_nex{nex0}.npy`` 并创建目录，只是跳过 ``do_fit_and_report``）；
   阶段 3（含对比图与 bestfit）受 ``parts[0] <= 3`` 保护。返回字典始终含
   ``"saved"`` 列表；仅当阶段 1 执行时含 ``"fh"``（``{nex: array}``）。
   ``do_fit_and_report`` 没有返回值（``None``），其拟合结果通过文件传递。
4. **输出目录**：``run_fh`` 创建 ``<out_dir>/fh``、``<out_dir>/bestfit``、
   ``<out_dir>/fit_nex{nex0}`` 及各窗口子目录；单独调用
   ``compute_fh`` / ``do_fit_and_report`` / ``plot_fh`` / ``plot_para`` /
   ``plot_para_cmp`` 时，``save_path`` 的父目录或 ``save_dir`` 必须由调用方
   预先创建（这些函数不 ``makedirs``）。
5. **状态门控 schema**：``_status_by_z`` 只认 ``fit_status_by_z`` 中逐元素
   的 ``identifiable``/``prior_constrained``（bytes 按 UTF-8 解码，其余
   ``str``）；旧 NPZ 若只有聚合 ``fit_status`` 会尝试广播为每 z 同状态，
   仍缺则标记 ``unavailable``。``_valid_fit_z`` 还要求参数与 ``chi2`` 数组
   形状严格 ``(n_sample, Nz)``、样本轴一致、无 NaN/inf，否则对应 z 无效并
   导致整张图跳过；原因通过 ``_log_plot_skip`` 打印。
6. **常数模型参数键**：``fh_model`` 只读取 ``p["c0"]``，闭式
   ``fh_model_jacobian`` 只返回键 ``"c0"``；若 ``fitpa.p0`` 含额外键且未显式
   提供匹配的 ``fitpa.jacobian``，``fit`` 的解析 Jacobian 可辨识性门会抛
   ``ValueError``（键集合不一致）。若 ``fitpa.jacobian`` 非空则原样使用，
   不做覆盖。
7. **画图数据与范围**：``plot_fh`` 中每个 ``nex`` 的误差棒为按样本轴
   ``mean(0)`` 与 ``sem(_fh, jackknife=False)[:, z]``；``c0_data`` 键为 z、
   值为 ``(c0_mean, c0_err)``，色带可用 ``band_t_range``（闭区间）限制到
   拟合窗，否则横跨全部 ``t_vals``；若 ``z_list`` 含重复 z 会重复覆盖同名
   文件并重复 append 路径。``all_fh`` 为空时 ``next(iter(all_fh.keys()))``
   抛 ``StopIteration``。
8. **bestfit 流程**：``bestfit_params`` 是 dict，需包含 ``dt_start``、
   ``dt_end``、``nex``；读取对应 ``fit_nex{nex0}/dt{start}_{end}/
   fit_dt{start}_{end}.npz`` 的 ``c0`` 列，并用
   ``_valid_fit_z(_bf_fit, ["c0"], Nz)`` 同时校验 ``c0`` 与 ``chi2`` 列；
   仅对有显式可辨识状态且有限的 z 计算 ``mean/sem(jackknife=False)``。NPZ
   读取/字段/形状异常（``OSError, KeyError, TypeError, ValueError``）会被
   捕获并写 skip 日志；但随后加载 ``fh/FH_nex{nex}.npy`` 缺失会直接向上抛
   ``OSError``。``plot_fh`` 以单 nex 字典调用，输出 ``bestfit/z{z}.png``。
9. **数值/单位约定**：FH 变换与拟合均为无量纲裸矩阵元比值；时间坐标为格点
   时间步；``sem(..., jackknife=False)`` 使用 ddof=0 标准差（非
   jackknife 放大）。``chi2`` 为 lsqfit 的 ``chi2/dof``，汇总表与图显示其
   均值；``chi2.png`` 散点带 y=1 参考线、默认 ``ylim=(0,2)``。
10. **旧说明兼容**：模块旧文档中的公式与文件名约定均保留；本说明补充了
    实际门控、阶段与 ``nex`` 行为。不要在 ``compute_fh`` 中改用周期滚动，
    否则会破坏 ``nex=0`` 时 ``FH(0)=R(0,0)`` 与 ``nex>0`` 前导零行契约。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ._disconnected import (aggregate_fit_statuses, fit_status_from_samples,
                            sem)
from ._fitter import (FitParams, fit, fit_report_lines, make_summary_table)
from ._plots import plot_errbar, plot_scatter


@dataclass
class FHParams:
    """06_FH 工作流参数集合（``@dataclass``）。

    Attributes
    ----------
    conf_short : str
        系综短标识；输入路径 ``<data_root>/<conf_short>/P<P>/<dir>/`` 与
        输出路径 ``<out_root>/<conf_short>/P<P>/`` 均使用它。
    P : int
        动量大小；用于输入子目录 ``P<P>`` 与图标题。
    nexmax : int, default 2
        计算/绘制的最大 ``nex``；``run_fh`` 生成
        ``range(nexmax+1)`` 的 ``FH_nex{n}.npy`` 与叠加图。
    ave_dirs : list[str], default ``["pos_x","pos_y","pos_z",
        "neg_x","neg_y","neg_z"]``
        参与平均的六个方向子目录名；顺序决定求和次序（数值上等权）。
    z_list : list[int], default ``list(range(8))``
        ``plot_fh`` 要输出图片的 z 列表；同时用于 bestfit 选择要计算色带的
        z（仅当 z 小于 c0 数组列数且有效）。
    z_step : int, default 3
        多窗口对比图对 z 抽样步长（实际用 ``np.arange(Nz)[::z_step]``）。
    xoffset : float, default 0.2
        ``plot_fh`` 多 ``nex`` 误差棒横坐标错开参数。
    fh_xlim : list[float], default ``[2.5, 11.5]``
        FH 图横轴范围。
    fh_ylim : list[float], default ``[-0.1, 1.1]``
        FH 图纵轴范围。
    para_xlim : list[float], default ``[-0.5, 24.5]``
        参数/chi2 vs z 图的横轴范围。
    param_ylim : dict[str, list[float]], default 含 c0/c1/c2/dE
        逐参数名纵轴范围；``plot_para``/``plot_para_cmp`` 用
        ``params.param_ylim.get(name)``，缺失键时为 ``None``（自动范围）。
        ``c2`` 当前模型未使用，保留以兼容参考参数表。

    Notes
    -----
    本类不做参数校验，非法 ``P``/空方向列表/越界 z 将在下游读取或绘图时
    表现为 ``OSError``/跳过日志（z 超过 Nz 时 ``plot_fh`` 打印 Warning 并
    continue）。
    """

    conf_short: str
    P: int                       # 动量大小
    nexmax: int = 2              # FH 时 τ 两端去掉点数循环上限
    ave_dirs: list = field(default_factory=lambda: [
        "pos_x", "pos_y", "pos_z", "neg_x", "neg_y", "neg_z"])
    z_list: list = field(default_factory=lambda: list(range(8)))
    z_step: int = 3
    xoffset: float = 0.2
    fh_xlim: list = field(default_factory=lambda: [2.5, 11.5])
    fh_ylim: list = field(default_factory=lambda: [-0.1, 1.1])
    para_xlim: list = field(default_factory=lambda: [-0.5, 24.5])
    param_ylim: dict = field(default_factory=lambda: {
        "c0": [-0.1, 1.0], "c1": [-0.5, 0.5],
        "c2": [-0.1, 0.1], "dE": [0.0, 1.0]})


def load_one_ratio(data_root: str, conf_short: str, P: int, dir: str) -> np.ndarray:
    """读取单个方向的 ratio 数组。

    Parameters
    ----------
    data_root : str
        输入数据根目录。
    conf_short : str
        系综短标识。
    P : int
        动量大小，用于子目录 ``P<P>``。
    dir : str
        方向子目录名（如 ``"pos_x"``、``"neg_z"``）。

    Returns
    -------
    np.ndarray
        ``np.load(<data_root>/<conf_short>/P<P>/<dir>/ratio.npy)`` 的内容，
        约定形状 ``(Nsample, dt, dtau, Nz)``；不校验维度/形状。

    Raises
    ------
    FileNotFoundError
        文件不存在时抛出，消息包含完整路径。
    OSError
        文件存在但无法读取/格式损坏由 ``np.load`` 抛出。

    Notes
    -----
    使用 ``os.path.exists`` 先行判断，仅捕获缺失场景；不创建目录、不修改
    文件。
    """
    path = os.path.join(data_root, conf_short, f"P{P}", dir, "ratio.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"ratio file not found: {path}")
    return np.load(path)


def compute_fh(ratio: np.ndarray, save_path: str, nex: int = 0,
               verbose=True) -> np.ndarray:
    """计算 FH 变换（显式零填充的前向差分）并保存为 ``.npy``。

    Parameters
    ----------
    ratio : np.ndarray, shape (Nsample, dtmax, dtau_max, Nz)
        方向平均后的 ratio 数据；只读取 ``dtmax``（axis 1）、
        ``dtau`` 切片（axis 2）与 ``Nz``（axis 3）。
    save_path : str
        输出 ``.npy`` 路径；父目录须已存在。
    nex : int, default 0
        τ 方向两端各去掉的点数；要求非负整数（本函数不做校验）。
    verbose : bool, default True
        是否打印计算/形状/保存路径日志。

    Returns
    -------
    np.ndarray, shape (Nsample, dtmax, Nz), dtype float64
        ``FH(t) = S(t) − S(t−1)``，其中 ``S(t) = Σ_{τ=nex}^{t−nex} R(t,τ)``
        仅对 ``t ≥ 2·nex`` 填充，其他行 ``S(t)=0``；``previous`` 通过前置
        零列实现，``S(-1)=0``。因此 ``nex=0`` 时 ``FH(0)=R(0,0)``；
        ``nex>0`` 时 ``FH(0)=0`` 且前 ``2·nex`` 行为 0（从 ``t=2nex``
        开始有值）。数组已写入 ``save_path``（``np.save``）。

    Raises
    ------
    本函数不显式校验 ``ratio`` 维度或 ``nex``；形状不足/切片越界由
    ``ratio.shape`` 解包或 numpy 索引抛 ``ValueError``/``IndexError``；
    ``np.save`` 路径不可写时抛 ``OSError``。

    Notes
    -----
    * **禁止用 ``np.roll``**：FH 不是周期量，回绕会把最大 ``tsep`` 行的
      累加搬到第 0 行（使 ``FH(0)=-S(tmax)``），必须用显式零填充。
    * 预分配 ``temp``/``previous`` 均为默认 float64；如果 ``ratio`` 为复数，
      赋值会丢弃虚部并伴随 numpy 警告（上游 ratio 为实数组）。
    * 对每个 ``dt ∈ [2·nex, dtmax)`` 求和范围是
      ``ratio[:, dt, nex:dt−nex+1, :]``，长度 ``dt+1−2·nex``。
    """
    if verbose:
        # 记录当前 nex；nex 越大，求和与差分两端去掉的 τ 点越多
        print(f"  computing FH (nex={nex}) ")

    Nsample, dtmax, _, Nz = ratio.shape
    temp = np.zeros((Nsample, dtmax, Nz))
    # S(t)=Σ_{τ=nex}^{t−nex} R(t,τ)，仅 t>=2nex 有定义；其余行保持 0
    for dt in range(2 * nex, dtmax):
        temp[:, dt] = ratio[:, dt, nex:dt - nex + 1, :].sum(axis=1)
    # 显式前置零列实现 S(-1)=0，再右移一列：previous[t]=S(t-1)，禁止 np.roll 周期回绕
    previous = np.concatenate(
        (np.zeros((Nsample, 1, Nz), dtype=temp.dtype), temp[:, :-1]), axis=1)
    # FH(t)=S(t)-S(t-1)：nex=0 时 FH(0)=R(0,0)；nex>0 时前 2nex 行为 0
    fh = temp - previous

    if verbose:
        print(f"    FH shape: (Nsample, dt, z) = {fh.shape}")
    # 保存 (Nsample, dtmax, Nz) FH 数组；save_path 父目录须已存在
    np.save(save_path, fh)
    if verbose:
        print(f"    FH saved to: {save_path}")
    return fh


def fh_model(t, p):
    """FH 常数拟合模型：``FH(t) ≈ c0``。

    Parameters
    ----------
    t : float or array-like
        时间坐标（格点时间步）；内部转成 float64 数组。
    p : dict
        参数映射，需含 ``c0``；其他键被忽略。

    Returns
    -------
    np.ndarray
        ``p["c0"] * np.ones_like(np.asarray(t, dtype=np.float64))``，形状与
        转换后的 ``t`` 相同（标量 ``t`` 时为 0 维数组）。

    Raises
    ------
    KeyError
        ``p`` 缺少 ``c0`` 时由下标访问抛出。
    """
    return p["c0"] * np.ones_like(np.asarray(t, dtype=np.float64))


def fh_model_jacobian(t, p):
    """常数模型的闭式参数 Jacobian。

    Parameters
    ----------
    t : float or array-like
        时间坐标；仅用于确定输出形状与 dtype。
    p : dict
        拟合参数字典；本函数完全忽略（``del p``），但签名保持
        ``(t, p)`` 以适配 ``_fitter`` 的解析 Jacobian 调用约定。

    Returns
    -------
    dict[str, np.ndarray]
        仅含键 ``"c0"``，值为 ``np.ones_like(np.asarray(t,
        dtype=np.float64))``。

    Notes
    -----
    返回键集合必须与 ``FitParams.p0`` 一致；若调用方构造多参数 ``p0``
    且没有提供自定义 Jacobian，``fit`` 会因键不匹配抛 ``ValueError``。
    """
    del p
    return {
        "c0": np.ones_like(np.asarray(t, dtype=np.float64)),
    }


def plot_fh(all_fh: dict, save_dir: str, params: FHParams,
            c0_data: dict = None, band_t_range: tuple = None,
            verbose=True) -> list:
    """按 z 绘制多 ``nex`` 的 FH 误差棒图（每个 z 一张），可叠加 c0 色带。

    Parameters
    ----------
    all_fh : dict[int, np.ndarray]
        ``{nex: FH数组}``，数组形状 ``(Nsample, dt_max, Nz)``；必须非空
        （实现用 ``next(iter(...))`` 取第一项的形状）。
    save_dir : str
        图片输出目录（须已存在）；每个 z 保存为 ``<save_dir>/z{z}.png``。
    params : FHParams
        提供 ``z_list``、``fh_xlim``、``fh_ylim``、``xoffset``、
        ``conf_short``、``P``。
    c0_data : dict[int, tuple[float, float]] | None, default None
        可选色带映射 ``{z: (c0_mean, c0_err)}``；仅键存在于其中且 z 在
        ``params.z_list`` 的图会画灰色 ``[mean−err, mean+err]`` 色带。
    band_t_range : tuple[int, int] | None, default None
        色带横坐标闭区间 ``(start, end)``，实现为
        ``np.arange(start, end+1, dtype=float)``；``None`` 时横跨全部
        ``t_vals = np.arange(dt_max)``。
    verbose : bool, default True
        z 超过数据 Nz 时是否打印 Warning（跳过该 z）。

    Returns
    -------
    list[str]
        成功保存的图片路径列表（按 ``params.z_list`` 顺序）。

    Raises
    ------
    StopIteration
        ``all_fh`` 为空时取第一项键触发。
    ValueError / KeyError
        数组维度不符合 ``(Nsample, dt_max, Nz)`` 解包或缺少字段时抛出。
    OSError
        保存路径目录不存在/不可写时由 matplotlib 抛出。

    Notes
    -----
    1. 对每个 ``z``（遍历 ``params.z_list``）：
       * 若 ``z >= Nz``，verbose 打印 Warning 并跳过；
       * 将 ``all_fh`` 按 nex 排序，每个 nex 构造
         ``{f"nex={nex}": (mean_t, sem_t)}``，其中
         ``mean_t = _fh.mean(0)[:, z]``、
         ``sem_t = sem(_fh, jackknife=False)[:, z]``（ddof=0）；
       * 若 ``c0_data`` 含该 z，画常数色带，标签
         ``f"c0 = {c0_mean:.3f} ± {c0_err:.3f}"``；
       * 调 ``plot_errbar(t_vals, _data, save_dir/z{z}.png, xlabel="t",
         ylabel="FH", xlim=params.fh_xlim, ylim=params.fh_ylim,
         x_offset=params.xoffset, title=..., show_band=..., band_*)``。
    2. 多 nex 曲线在横坐标上按 ``x_offset`` 对称错开；所有 z 共用同一
       ``t_vals`` 与坐标轴范围。
    3. 不创建 ``save_dir``，不修改 ``all_fh``/``c0_data``。
    """
    saved = []
    _first_nex = next(iter(all_fh.keys()))
    _, dt_max, Nz = all_fh[_first_nex].shape
    t_vals = np.arange(dt_max)

    for _iz in params.z_list:
        if _iz >= Nz:
            if verbose:
                print(f"    Warning: z={_iz} exceeds Nz={Nz}, skipping")
            continue

        _data = {}
        for _nex, _fh in sorted(all_fh.items()):
        # 每个 nex 一条误差棒：样本均值与 sem(jackknife=False)（ddof=0）
            _data[f"nex={_nex}"] = (_fh.mean(0)[:, _iz],
                                    sem(_fh, jackknife=False)[:, _iz])

        _show_band = False
        _band_x = _band_down = _band_up = _band_label = None
        # 可选 c0 色带：常数 mean±err，横向限制由 band_t_range 控制（闭区间）
        if c0_data is not None and _iz in c0_data:
            c0_mean, c0_err = c0_data[_iz]
            _show_band = True
            if band_t_range is not None:
                _band_x = np.arange(band_t_range[0], band_t_range[1] + 1,
                                    dtype=float)
            else:
                _band_x = t_vals
            _band_down = np.full_like(_band_x, c0_mean - c0_err, dtype=float)
            _band_up = np.full_like(_band_x, c0_mean + c0_err, dtype=float)
            _band_label = f"c0 = {c0_mean:.3f} ± {c0_err:.3f}"

        # 每个 z 输出一张多 nex 叠加图
        sp = os.path.join(save_dir, f"z{_iz}.png")
        plot_errbar(t_vals, _data, sp,
                    xlabel="t", ylabel="FH",
                    xlim=params.fh_xlim, ylim=params.fh_ylim,
                    x_offset=params.xoffset,
                    title=f"{params.conf_short}, P={params.P}, z={_iz}",
                    show_band=_show_band, band_x=_band_x,
                    band_y_down=_band_down, band_y_up=_band_up,
                    band_label=_band_label)
        saved.append(sp)
    return saved


def do_fit_and_report(fh: np.ndarray, save_dir: str, fitpa: FitParams,
                      params: FHParams, debug: bool = False,
                      debugsample: int = 20, verbose=True):
    """对 FH 数组逐 z、逐样本拟合常数模型，并写出报告与拟合结果 NPZ。

    Parameters
    ----------
    fh : np.ndarray, shape (Nsample, dt_max, Nz)
        ``compute_fh`` 输出或读回的 FH 数组（样本轴 0、时间轴 1、z 轴 2）。
    save_dir : str
        输出目录（须已存在）；写 ``report_{window_tag}.txt`` 与
        ``fit_{window_tag}.npz``，其中 ``window_tag="dt{dt_start}_{dt_end}"``。
    fitpa : FitParams
        拟合参数：``p0``（通常仅 ``{"c0": ...}``）、``dt_start``、
        ``dt_end``、``nex``、``svdcut``、``prior``、``jacobian``、
        ``debugNfit`` 不使用。若 ``fitpa.jacobian is None``，自动用
        ``replace(fitpa, jacobian=fh_model_jacobian)``。
    params : FHParams
        提供 ``conf_short``（报告标题）及参数（其余字段本函数未直接使用）。
    debug : bool, default False
        传给 ``fit`` 的调试开关；为 True 时只拟合前
        ``min(debugsample, Nsample)`` 个样本。
    debugsample : int, default 20
        调试模式下实际拟合的样本数上限。
    verbose : bool, default True
        是否打印窗口信息、逐 z 耗时、保存路径与每样本拟合日志。

    Returns
    -------
    None
        本函数不返回结果字典；拟合数组与状态元数据写入
        ``fit_{window_tag}.npz``。NPZ 键包括：
        * ``param_names + ["chi2"]``：形状 ``(Nfit, Nz)`` 的样本数组
          （``Nfit = min(debugsample, Nsample) if debug else Nsample``）；
        * 聚合：``fit_status``、``fit_reason``（0 维/字符串数组）；
        * 逐 z：``fit_status_by_z``（``<U32``）、``fit_reason_by_z``
          （``<U256``）、``condition_number``、``effective_rank``、
          ``sample_rank``。

    Raises
    ------
    ValueError
        ``fh`` 无法解包为三维、``fit`` 内部可辨识性/输入校验失败，或
        ``fitpa.p0`` 与默认 Jacobian 键集合不匹配。
    RuntimeError / np.linalg.LinAlgError
        ``fit`` 内部协方差/模型 Jacobian 数值问题。
    OSError
        报告/NPZ 无法写入。

    Notes
    -----
    * 逐 z 调用 ``fit(y_coor=fh[:, t_vals, z], x_coor=t_vals,
      model=fh_model, fitpa=model_fitpa, jackknife=False, debug=debug,
      debugNfit=debugsample)``；``t_vals = np.arange(dt_start, dt_end+1,
      dtype=int)``。``fit`` 返回的数组长度为 Nsample，本函数只取前 ``Nfit``
      行存入 ``(Nfit, Nz)`` 矩阵。
    * 状态经 ``fit_status_from_samples(_fit_result, _last_fit,
      has_prior=(fitpa.prior is not None and len(fitpa.prior) > 0))`` 汇总
      为逐 z 状态/原因；有效秩/样本秩来自每 z 的协方差
      ``covariance_effective_rank(_cov, fitpa.svdcut)`` /
      ``covariance_sample_rank(_cov)``。
    * 报告文本：``fit_report_lines`` 头部（model、fitpa、窗口/nex）+ 逐 z
      条件数/状态/秩/跳过原因/``_last_fit.format(maxline=True)`` + 汇总表
      （仅状态可辨识且四列全有限时显示参数与 chi2 的 mean(sem*1e3 取整)，
      否则 N/A）；最后用 ``aggregate_fit_statuses`` 把逐 z 状态聚合成总
      ``fit_status/fit_reason``，并插到报告头部空白行之后（``insert(6/7)``）。
    * ``save_dir`` 不由本函数创建；直接调用前需确保存在。
    """
    Nsample, _, Nz = fh.shape
    dt_start, dt_end = fitpa.dt_start, fitpa.dt_end
    param_names = list(fitpa.p0.keys())
    window_tag = f"dt{dt_start}_{dt_end}"
    t_vals = np.arange(dt_start, dt_end + 1, dtype=int)
    # 若调用方未提供 Jacobian，自动补上常数模型闭式 Jacobian（键仅 c0）
    model_fitpa = (
        fitpa if fitpa.jacobian is not None
        else replace(fitpa, jacobian=fh_model_jacobian)
    )

    Nfit = min(debugsample, Nsample) if debug else Nsample
    if verbose:
        print(f"\n    fitting window: t = [{dt_start}, {dt_end}], "
              f"Nfit = {Nfit}/{Nsample}")

    all_fit_result = {name: np.full((Nfit, Nz), np.nan)
                      for name in param_names + ["chi2"]}
    all_cond = np.zeros(Nz)
    fit_status_by_z = np.full(
        Nz, "statistically_unidentifiable", dtype="<U32")
    fit_reason_by_z = np.full(Nz, "", dtype="<U256")
    effective_rank_by_z = np.zeros(Nz, dtype=np.int64)
    sample_rank_by_z = np.zeros(Nz, dtype=np.int64)

    lines = fit_report_lines(
        f"Fit Report, {window_tag}, nex={fitpa.nex}", {
            "model": "FH(t) = c0",
            "fitpa": f"p0={fitpa.p0}, t=[{dt_start},{dt_end}]",
        })

    for _iz in range(Nz):
        _tz = time.perf_counter()
        # 抽取当前 z 在拟合窗口上的 (Nsample, Ndata) 数据并逐样本拟合
        y_data = fh[:, t_vals, _iz]

        # 固定 jackknife=False；debug=True 时仅拟合前 debugsample 个样本
        _fit_result, _cov, _cond, _last_fit = fit(
            y_coor=y_data, x_coor=t_vals, model=fh_model, fitpa=model_fitpa,
            jackknife=False, debug=debug, debugNfit=debugsample)
        fit_status, fit_reason, _finite_mask = fit_status_from_samples(
            _fit_result, _last_fit,
            has_prior=fitpa.prior is not None and len(fitpa.prior) > 0)
        if verbose:
            print(f"z = {_iz}, time = {time.perf_counter() - _tz:.2f}s")

        for name in param_names + ["chi2"]:
            all_fit_result[name][:, _iz] = _fit_result[name][:Nfit]
        all_cond[_iz] = _cond
        fit_status_by_z[_iz] = fit_status
        fit_reason_by_z[_iz] = fit_reason
        # 逐 z 计算协方差有效秩与样本秩（与总体可辨识门一致）
        from ._fitter import covariance_effective_rank, covariance_sample_rank
        effective_rank_by_z[_iz] = covariance_effective_rank(
            _cov, fitpa.svdcut)
        sample_rank_by_z[_iz] = covariance_sample_rank(_cov)

        lines.append(f"  z = {_iz}: condition number = {_cond:.3g}")
        lines.append(f"  fit status = {fit_status}")
        lines.append(f"  effective covariance rank = {effective_rank_by_z[_iz]}")
        lines.append(f"  sample covariance rank = {sample_rank_by_z[_iz]}")
        if fit_status not in ("identifiable", "prior_constrained"):
            lines.append(f"  fit skipped: {fit_reason}")
        if _last_fit is not None:
            lines.append(_last_fit.format(maxline=True))
        lines.append("")

    lines.append("=" * 72)
    lines.append(f"  Summary Table, {window_tag}, nex={fitpa.nex}")
    lines.append("=" * 72)
    summary_rows = []
    for _iz in range(Nz):
        row = [str(_iz)]
        valid = (fit_status_by_z[_iz] in ("identifiable", "prior_constrained")
                 and all(np.isfinite(all_fit_result[name][:, _iz]).all()
                         for name in param_names + ["chi2"]))
        if valid:
            for name in param_names:
                mean = all_fit_result[name][:, _iz].mean()
                err = sem(all_fit_result[name][:, _iz], False)
                row.append(f"{mean:.3f}({err * 1e3:.0f})")
            row.append(f"{all_fit_result['chi2'][:, _iz].mean():.2g}")
        else:
            row.extend(["N/A"] * (len(param_names) + 1))
        summary_rows.append(row)
    # 汇总表仅展示状态显式可辨识且参数/chi2 全有限的 z 列
    lines.append(make_summary_table(["z"] + param_names + ["chi2/dof"],
                                    summary_rows))
    lines.append("")

    # 将逐 z 状态/原因聚合为窗口级 fit_status/fit_reason 并插入报告头部
    aggregate_status, aggregate_reason = aggregate_fit_statuses(
        fit_status_by_z, fit_reason_by_z)
    # fit_report_lines 头部占 6 行（含末尾空行），在此插入聚合状态与原因
    lines.insert(6, f"  fit status      : {aggregate_status}")
    lines.insert(7, f"  fit reason      : {aggregate_reason}")
    with open(os.path.join(save_dir, f"report_{window_tag}.txt"), "w") as f:
        f.write("\n".join(lines))
    np.savez(os.path.join(save_dir, f"fit_{window_tag}.npz"),
    # NPZ 保存 (Nfit,Nz) 样本数组 + 聚合/逐 z 状态、条件数与秩元数据
             **all_fit_result,
             fit_status=np.asarray(aggregate_status),
             fit_status_by_z=fit_status_by_z,
             fit_reason=np.asarray(aggregate_reason),
             fit_reason_by_z=fit_reason_by_z,
             condition_number=all_cond,
             effective_rank=effective_rank_by_z,
             sample_rank=sample_rank_by_z)
    if verbose:
        print(f"    report saved to: {save_dir}/report_{window_tag}.txt")
        print(f"    fit result saved to: {save_dir}/fit_{window_tag}.npz")


# 画图/汇总门控只接受显式可辨识与 prior 约束两种状态；其余一律视为不可用
_PLOT_FIT_STATUSES = frozenset(("identifiable", "prior_constrained"))


def _mapping_value(mapping, name):
    """从 dict-like 对象读取字段，不凭空构造默认值（内部辅助）。

    Parameters
    ----------
    mapping : object
        支持 ``.get(name)`` 的映射，或支持 ``mapping[name]`` 的下标对象
        （例如 ``np.lib.npyio.NpzFile``）。
    name : str
        字段名。

    Returns
    -------
    object or None
        成功时返回字段；``.get`` 返回 ``None`` 或访问抛
        ``KeyError``/``IndexError``/``TypeError`` 时返回 ``None``。

    Notes
    -----
    先尝试 ``mapping.get(name)``；若对象没有 ``get`` 属性
    （``AttributeError``），再尝试 ``mapping[name]``。这兼容 ``dict`` 与
    ``np.load`` 返回的 ``NpzFile``；不捕获其他异常。
    """
    try:
        value = mapping.get(name)
    except AttributeError:
        try:
            value = mapping[name]
        except (KeyError, IndexError, TypeError):
            return None
    except (KeyError, IndexError, TypeError):
        return None
    return value


def _status_by_z(fit_result, nz):
    """解析并返回逐 z 的显式拟合状态数组与诊断原因（内部辅助）。

    Parameters
    ----------
    fit_result : mapping
        包含 ``fit_status_by_z`` 字段的拟合结果/NPZ。
    nz : int
        期望的 z 列数。

    Returns
    -------
    tuple[np.ndarray, str]
        * ``statuses``：``dtype=object``、长度 ``nz`` 的数组。仅把
          ``"identifiable"`` / ``"prior_constrained"`` 保留为可用状态，其余
          （缺失、畸形、未知字符串）填 ``"unavailable"``；
        * ``reason``：诊断说明。规则：
          - 字段缺失 → ``"fit_status_by_z is missing"``；
          - 无法转数组 → ``"fit_status_by_z is not an array"``；
          - 非一维或长度 ≠ nz → ``"fit_status_by_z shape ... does not match"``；
          - 没有任何可用状态 → ``"fit_status_by_z has no explicit usable status"``；
          - 至少一个可用（可能含不可用混合）→
            ``"fit_status_by_z contains unavailable or unknown z statuses"``。

    Raises
    ------
    本函数不抛异常（捕获 ``TypeError/ValueError`` 转为 unavailable）。

    Notes
    -----
    * 字节元素按 ``decode("utf-8", errors="replace")``，其他元素 ``str()``。
    * 与 :func:`_valid_fit_z` 配合：即便存在可用状态，只要任一参数/chi2
      字段缺失/形状错/非有限，对应 z 仍会被置无效。
    """
    # 严格解析逐 z 状态：仅认 identifiable / prior_constrained（含 bytes 解码）
    raw = _mapping_value(fit_result, "fit_status_by_z")
    if raw is None:
        return np.full(nz, "unavailable", dtype=object), \
            "fit_status_by_z is missing"
    try:
        raw = np.asarray(raw)
    except (TypeError, ValueError):
        return np.full(nz, "unavailable", dtype=object), \
            "fit_status_by_z is not an array"
    if raw.ndim != 1 or raw.size != nz:
        return np.full(nz, "unavailable", dtype=object), \
            f"fit_status_by_z shape {raw.shape} does not match ({nz},)"

    statuses = np.full(nz, "unavailable", dtype=object)
    for iz, value in enumerate(raw):
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8", errors="replace")
        else:
            value = str(value)
        if value in _PLOT_FIT_STATUSES:
            statuses[iz] = value
    if not np.any(np.isin(statuses, list(_PLOT_FIT_STATUSES))):
        return statuses, "fit_status_by_z has no explicit usable status"
    return statuses, "fit_status_by_z contains unavailable or unknown z statuses"


def _valid_fit_z(fit_result, param_names, nz):
    """判断每个 z 列是否同时满足“状态显式可用 + 拟合字段完整有限”。

    Parameters
    ----------
    fit_result : mapping
        拟合结果字典或 NPZ，应含 ``fit_status_by_z`` 与
        ``param_names + ["chi2"]`` 字段。
    param_names : list[str]
        拟合参数名列表（来自 ``fitpa.p0.keys()``）。
    nz : int
        期望 z 列数。

    Returns
    -------
    tuple[np.ndarray, str]
        * ``valid``：长度 ``nz`` 的布尔数组，逐 z 标记可用；
        * ``reason``：来自 ``_status_by_z`` 的状态原因，或在较早失败时候选
          字段缺失/形状/非数值的原因。字段缺失/畸形时返回全 False。

    Raises
    ------
    本函数不抛异常：转换/数值检查中的 ``TypeError``/``ValueError`` 被捕获并
    返回全零布尔数组与说明。

    Notes
    -----
    检查顺序：
    1. 调 ``_status_by_z`` 得到候选状态掩码
       ``valid = np.isin(statuses, list(_PLOT_FIT_STATUSES))``；
    2. 对 ``list(param_names) + ["chi2"]`` 的每个字段：
       - ``_mapping_value`` 缺失 → 全 False，``"fit field {name} is missing"``；
       - 转 ``np.asarray`` 失败 → 对应 invalid；
       - 非二维或第二维 ≠ nz → 全 False，shape 消息；
       - 各字段第一维（样本轴）必须一致 → 否则同样全 False；
       - ``valid &= np.isfinite(array).all(axis=0)``；非数值类型 →
         全 False，``"fit field {name} is non-numeric"``；
    3. 若 ``sample_size == 0`` → 全 False，``"fit fields have no samples"``。
    函数末尾两种情况都返回 ``(valid, status_reason)``；调用方用
    ``np.any(valid[::z_step])`` 判断是否仍有可画 z。
    """
    # 仅在显式可用状态基础上继续检查各拟合字段的形状与有限性
    statuses, status_reason = _status_by_z(fit_result, nz)
    # 候选有效 z 掩码：后续与每个参数/chi2 字段逐列有限性做与运算
    valid = np.isin(statuses, list(_PLOT_FIT_STATUSES))
    sample_size = None
    for name in list(param_names) + ["chi2"]:
        value = _mapping_value(fit_result, name)
        if value is None:
            return np.zeros(nz, dtype=bool), f"fit field {name} is missing"
        try:
            array = np.asarray(value)
        except (TypeError, ValueError):
            return np.zeros(nz, dtype=bool), f"fit field {name} is invalid"
        if array.ndim != 2 or array.shape[1] != nz:
            return (np.zeros(nz, dtype=bool),
                    f"fit field {name} shape {array.shape} is not "
                    f"(n_sample, {nz})")
        if sample_size is None:
            sample_size = array.shape[0]
        elif array.shape[0] != sample_size:
            return (np.zeros(nz, dtype=bool),
                    "fit fields do not share the sample axis")
        try:
            valid &= np.isfinite(array).all(axis=0)
        except TypeError:
            return np.zeros(nz, dtype=bool), f"fit field {name} is non-numeric"
    if sample_size == 0:
        return np.zeros(nz, dtype=bool), "fit fields have no samples"
    if not np.any(valid):
        return valid, status_reason
    return valid, status_reason


def _log_plot_skip(path, reason, verbose):
    """在 verbose 模式下记录跳过绘图的诊断日志（内部辅助）。

    Parameters
    ----------
    path : str
        本应保存的图片路径或被跳过的窗口目录。
    reason : str
        跳过原因（如状态不可用、字段畸形等）。
    verbose : bool
        是否实际打印；为 False 时什么都不做。

    Returns
    -------
    None

    Notes
    -----
    输出格式固定为
    ``"    skip plot: {path} (fit status unavailable: {reason})"``，
    供测试/日志匹配。
    """
    if verbose:
        print(f"    skip plot: {path} (fit status unavailable: {reason})")


def plot_para(all_fit_result: dict, save_dir: str, fitpa: FitParams,
              params: FHParams, verbose=True) -> list:
    """绘制单个拟合窗口的参数 vs z 误差棒图与 chi2/dof 散点图。

    Parameters
    ----------
    all_fit_result : mapping
        单窗口拟合结果字典（``do_fit_and_report`` 写入的 NPZ 内容，或
        从 ``fit_data[tag]`` 取出的同结构字典）：需含各参数二维数组
        ``(n_sample, Nz)``、``chi2``、以及状态元数据
        ``fit_status_by_z``。
    save_dir : str
        图片输出目录（须已存在）；输出 ``{param_name}.png`` 与
        ``chi2.png``。
    fitpa : FitParams
        提供 ``p0.keys()``（参数顺序）与 ``dt_start``/``dt_end``（标题）。
    params : FHParams
        提供 ``para_xlim``、``param_ylim``、``conf_short``、``P``。
    verbose : bool, default True
        跳过绘图时是否打印 ``_log_plot_skip`` 日志。

    Returns
    -------
    list[str]
        成功生成的图片路径列表（每个可辨识参数一张，末尾可含
        ``chi2.png``）；无任何可画内容时返回空列表。

    Raises
    ------
    本函数对缺字段/畸形数组主要采用“记录跳过并返回”策略，不显式抛错；
    但若首参数字段无法转数组仍按无效形状跳过；matplotlib/文件系统异常
    （如目录不存在）会向上抛出。

    Notes
    -----
    * 参数名列表为空时立即记录 ``"no fit parameters"`` 并返回空列表。
    * 用第一个参数数组的形状确定 ``Nz``；若不是二维则记录
      ``"fit parameter shape is invalid"`` 并返回。
    * ``status_valid, status_reason = _valid_fit_z(all_fit_result,
      param_names, Nz)``；逐参数：
      - 若没有任何可用 z（``not np.any(status_valid)``），记录该参数图跳过
        并 ``continue``；
      - 对可用 z 计算 ``mean`` 与 ``sem(..., jackknife=False)``，不可用 z
        填 NaN；
      - 调 ``plot_errbar(z_vals, {name: (means, errors)}, ...,
        xlabel="z", ylabel=name, xlim=params.para_xlim,
        ylim=params.param_ylim.get(name),
        title=f"{conf_short}, P={P}, fit: tsep=[{dt_start},{dt_end}]",
        x_offset=0.3, figsize=(10,6), dpi=150)``。
    * ``chi2`` 图：若字段缺失或无可用 z，记录跳过并提前返回已保存参数图；
      否则对可用 z 求均值，调 ``plot_scatter`` 画 ``chi2/dof``（固定
      ``ylim=[0,2]``、带 y=1 参考线、标签 ``chi2/dof=1``）。
    * 图标题/纵轴不显示 ``fitpa.nex``（仅标题窗口）；每 z 的误差来自样本轴
      标准差（ddof=0）。
    """
    saved = []
    param_names = list(fitpa.p0.keys())
    if not param_names:
        _log_plot_skip(save_dir, "no fit parameters", verbose)
        return saved
    first = _mapping_value(all_fit_result, param_names[0])
    try:
        first = np.asarray(first)
    except (TypeError, ValueError):
        first = np.empty(0)
    if first.ndim != 2:
        _log_plot_skip(save_dir, "fit parameter shape is invalid", verbose)
        return saved
    Nz = first.shape[1]
    z_vals = np.arange(Nz)
    # 绘图前统一做状态+形状+有限性门控，避免把无效拟合画进图里
    status_valid, status_reason = _valid_fit_z(
        all_fit_result, param_names, Nz)

    for _name in param_names:
        _arr = np.asarray(_mapping_value(all_fit_result, _name))
        if not np.any(status_valid):
            sp = os.path.join(save_dir, f"{_name}.png")
            _log_plot_skip(sp, status_reason, verbose)
            continue
        means = np.full(Nz, np.nan)
        errors = np.full(Nz, np.nan)
        for _iz in range(Nz):
            if status_valid[_iz]:
                means[_iz] = _arr[:, _iz].mean()
                errors[_iz] = sem(_arr[:, _iz], jackknife=False)
        sp = os.path.join(save_dir, f"{_name}.png")
        # 参数误差棒：仅有效 z 有均值/标准误，其余为 NaN
        plot_errbar(z_vals, {_name: (means, errors)},
                    sp, xlabel="z", ylabel=_name,
                    xlim=params.para_xlim, ylim=params.param_ylim.get(_name),
                    title=f"{params.conf_short}, P={params.P}, "
                          f"fit: tsep=[{fitpa.dt_start},{fitpa.dt_end}]",
                    x_offset=0.3, figsize=(10, 6), dpi=150)
        saved.append(sp)

    _chi2_arr = _mapping_value(all_fit_result, "chi2")
    if _chi2_arr is None or not np.any(status_valid):
        sp = os.path.join(save_dir, "chi2.png")
        _log_plot_skip(sp, status_reason, verbose)
        return saved
    _chi2_arr = np.asarray(_chi2_arr)
    chi2_mean = np.full(Nz, np.nan)
    for _iz in range(Nz):
        if status_valid[_iz]:
            chi2_mean[_iz] = _chi2_arr[:, _iz].mean()
    sp = os.path.join(save_dir, "chi2.png")
    plot_scatter(z_vals, {"chi2/dof": chi2_mean}, sp,
                 xlabel="z", ylabel="chi2/dof",
                 xlim=params.para_xlim, ylim=[0, 2],
                 title=f"{params.conf_short}, P={params.P}, "
                       f"fit: tsep=[{fitpa.dt_start},{fitpa.dt_end}]",
                 x_offset=0.3, figsize=(10, 6), dpi=150,
                 show_hline=True, hline_y=1.0, hline_label="chi2/dof=1")
    saved.append(sp)
    return saved


def plot_para_cmp(fit_data: dict, save_dir: str, params: FHParams,
                  fitpa_list, verbose=True) -> list:
    """绘制多拟合窗口的参数/chi2 对比图（不同窗口叠加，z 按 ``z_step`` 抽样）。

    Parameters
    ----------
    fit_data : dict[str, mapping]
        以窗口标签 ``f"dt{dt_start}_{dt_end}"`` 为键的拟合结果字典（通常
        ``run_fh`` 阶段 3 从各窗口 ``fit_*.npz`` 装配）。
    save_dir : str
        图片输出目录（须已存在）；输出 ``{param_name}.png`` 与
        ``chi2.png``（对比图保存在该目录根下）。
    params : FHParams
        提供 ``z_step``、``para_xlim``、``param_ylim``、``conf_short``、``P``。
    fitpa_list : list[FitParams]
        参与对比的拟合窗口列表；参数顺序取 ``fitpa_list[0].p0.keys()``，
        标签/形状分别由各自 ``dt_start/dt_end`` 构造。列表为空或
        ``fit_data`` 为空时记录 ``"no fit windows"`` 并返回空列表。
    verbose : bool, default True
        跳过图时打印原因。

    Returns
    -------
    list[str]
        成功保存的对比图路径列表。

    Raises
    ------
    IndexError
        ``fitpa_list`` 非空但 ``fitpa_list[0].p0`` 为空时，代码会访问
        ``param_names[0]``（未做空保护）；或字段内容畸形在某些路径下索引
        失败。其余大部分缺失/畸形以跳过日志处理。
    OSError
        目录不可写/matplotlib 保存失败。

    Notes
    -----
    * ``Nz`` 的发现：遍历 ``fitpa_list``，取 ``fit_data[tag][param_names[0]]``
      第一个二维数组的列数；若全不合法则记录
      ``"fit parameter shapes are invalid"`` 并返回空列表。
    * 抽样坐标：``z_vals = np.arange(Nz)[::params.z_step]``（不是
      ``arange(0,Nz,z_step)`` 但等价于步长切片）。
    * 对每个窗口先算 ``window_data[tag] = _valid_fit_z(entry,
      param_names, Nz)``；若窗口缺失记为
      ``(None, "fit window result is missing")``。随后逐参数汇集：
      仅取窗口结果存在且抽样后仍有可用 z 的窗口；对全部可用 z 计算
      mean/sem（``sem(..., jackknife=False)``）后按 ``[::z_step]`` 抽样；
      若抽样均值含至少一个有限值则加入 ``_data``，键
      ``f"dt: {dt_start}~{dt_end}"``。无任何窗口数据时打印统一 skip 原因
      ``"no z has explicit identifiable/prior_constrained status and finite
      values"``。
    * 参数图用 ``plot_errbar(..., ylim=params.param_ylim.get(name),
      title=f"{conf_short}, P={P}, {name}", x_offset=0.3,
      figsize=(10,6), dpi=150)``；chi2 图用 ``plot_scatter(..., ylim=[0,2],
      show_hline=True, hline_y=1.0, hline_label="chi2/dof=1",
      title=f"{conf_short}, P={P}, chi2/dof")``，且只画抽样均值（无误差棒）。
    * 窗口标签只含 ``dt_start/dt_end``，不含 ``nex``；``fit_data`` 中重复
      窗口会覆盖。
    """
    saved = []
    if not fitpa_list or not fit_data:
        _log_plot_skip(save_dir, "no fit windows", verbose)
        return saved
    param_names = list(fitpa_list[0].p0.keys())

    Nz = None
    for _fitpa in fitpa_list:
        _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
        entry = _mapping_value(fit_data, _tag)
        first = _mapping_value(entry, param_names[0]) \
            if entry is not None else None
        try:
            first = np.asarray(first)
        except (TypeError, ValueError):
            continue
        if first.ndim == 2:
            Nz = first.shape[1]
            break
    if Nz is None:
        _log_plot_skip(save_dir, "fit parameter shapes are invalid", verbose)
        return saved
    z_vals = np.arange(Nz)[::params.z_step]
    window_data = {}
    for _fitpa in fitpa_list:
        _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
        entry = _mapping_value(fit_data, _tag)
        if entry is None:
            window_data[_tag] = (None, "fit window result is missing")
        else:
            window_data[_tag] = _valid_fit_z(entry, param_names, Nz)

    for _name in param_names:
        _data = {}
        for _fitpa in fitpa_list:
            _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
            entry = _mapping_value(fit_data, _tag)
            valid_z, _reason = window_data[_tag]
            if entry is None or not np.any(valid_z[::params.z_step]):
                continue
            _arr = np.asarray(_mapping_value(entry, _name))
            means = np.full(Nz, np.nan)
            errors = np.full(Nz, np.nan)
            for _iz in range(Nz):
                if valid_z[_iz]:
                    values = _arr[:, _iz]
                    means[_iz] = values.mean()
                    errors[_iz] = sem(values, jackknife=False)
            sampled_mean = means[::params.z_step]
            if np.isfinite(sampled_mean).any():
                _data[f"dt: {_fitpa.dt_start}~{_fitpa.dt_end}"] = (
                    sampled_mean, errors[::params.z_step])
        sp = os.path.join(save_dir, f"{_name}.png")
        if not _data:
            _log_plot_skip(
                sp,
                "no z has explicit identifiable/prior_constrained status "
                "and finite values",
                verbose,
            )
            continue
        # 多窗口叠加参数对比：不同 dt 窗口按 x_offset=0.3 错开
        plot_errbar(z_vals, _data, sp, xlabel="z", ylabel=_name,
                    xlim=params.para_xlim, ylim=params.param_ylim.get(_name),
                    title=f"{params.conf_short}, P={params.P}, {_name}",
                    x_offset=0.3, figsize=(10, 6), dpi=150)
        saved.append(sp)

    # chi2/dof 多窗口对比（只画均值散点 + y=1 参考线）
    _chi2_data = {}
    for _fitpa in fitpa_list:
        _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
        entry = _mapping_value(fit_data, _tag)
        valid_z, _reason = window_data[_tag]
        if entry is None or not np.any(valid_z[::params.z_step]):
            continue
        _arr = np.asarray(_mapping_value(entry, "chi2"))
        means = np.full(Nz, np.nan)
        for _iz in range(Nz):
            if valid_z[_iz]:
                means[_iz] = _arr[:, _iz].mean()
        sampled_mean = means[::params.z_step]
        if np.isfinite(sampled_mean).any():
            _chi2_data[f"dt: {_fitpa.dt_start}~{_fitpa.dt_end}"] = (
                sampled_mean)
    sp = os.path.join(save_dir, "chi2.png")
    if not _chi2_data:
        _log_plot_skip(
            sp,
            "no z has explicit identifiable/prior_constrained status "
            "and finite values",
            verbose,
        )
        return saved
    plot_scatter(z_vals, _chi2_data, sp, xlabel="z", ylabel="chi2/dof",
                 xlim=params.para_xlim, ylim=[0, 2],
                 title=f"{params.conf_short}, P={params.P}, chi2/dof",
                 x_offset=0.3, figsize=(10, 6), dpi=150,
                 show_hline=True, hline_y=1.0, hline_label="chi2/dof=1")
    saved.append(sp)
    return saved


def run_fh(data_root, out_root, params: FHParams, fitpa_list,
           bestfit_params: dict = None, parts=(1, 3), verbose=True) -> dict:
    """06_FH 全链入口：六方向平均 → FH（多 nex）→ 拟合（多窗口）→ 全套图。

    Parameters
    ----------
    data_root : str
        输入数据根目录，布局
        ``<data_root>/<conf_short>/P<P>/<dir>/ratio.npy``。
    out_root : str
        输出根目录；自动创建
        ``<out_root>/<conf_short>/P<P>/{fh,bestfit,fit_nex{nex0}}`` 等目录。
    params : FHParams
        06 参数：方向列表、``nexmax``、``z_list``、坐标范围等。
    fitpa_list : list[FitParams]
        拟合窗口列表；要求非空（阶段 2 直接访问
        ``fitpa_list[0].nex``）。每个窗口的 ``p0``/``dt_start``/``dt_end``/
        ``nex``/``svdcut``/``prior``/``jacobian`` 传给
        ``do_fit_and_report``。
    bestfit_params : dict | None, default None
        可选的 bestfit 元数据，需含 ``dt_start``、``dt_end``、``nex``；
        提供时在阶段 3 读取对应窗口 fit NPZ 的 c0，并画
        ``bestfit/z{z}.png``（FH 曲线 + c0 色带）。
    parts : tuple[int, int], default (1, 3)
        断点续跑阶段控制，仅使用 ``parts[0]``：``<=1`` 计算 FH 与保存；
        ``<=2`` 执行各窗口拟合（但阶段 2 的读取/目录准备仍会做）；
        ``<=3`` 绘图（含对比图与 bestfit）。
    verbose : bool, default True
        是否打印各阶段形状/耗时/跳过提示。

    Returns
    -------
    dict
        * ``"saved"``：本函数及子绘图函数新增的图片路径列表（阶段 1 的 FH
          图、阶段 3 的单窗口图/对比图/bestfit 图依次追加）；
        * ``"fh"``：仅当 ``parts[0] <= 1`` 时存在，为
          ``{nex: FH数组}``（``nex=0..params.nexmax``）。

    Raises
    ------
    FileNotFoundError
        任一方向 ``ratio.npy`` 缺失（阶段 1）；或阶段 2/3 读取既有产物
        ``FH_nex{nex0}.npy`` / ``fit_*.npz`` 缺失（``np.load`` 抛
        ``FileNotFoundError``/``OSError``）。
    ValueError
        拟合阶段 ``fit`` 校验失败或参数键/Jacobian 不匹配等。
    FileNotFoundError / StopIteration
        bestfit 时若 ``fh/FH_nex{nex}.npy`` 缺失直接抛出（不在捕获范围）；
        ``plot_fh`` 空字典情况当前路径不会发生。
    OSError
        输出目录/报告/图片不可写。

    Notes
    -----
    * **阶段 1**（``parts[0] <= 1``）：
      1. 对 ``params.ave_dirs`` 逐个 ``load_one_ratio``，``np.mean(axis=0)``
         得 ``ratio_ave``；
      2. 在 ``fh_dir`` 中为 ``nex in range(nexmax+1)`` 调 ``compute_fh``，
         保存 ``FH_nex{nex}.npy`` 并收集 ``all_fh``；
      3. ``result["saved"] += plot_fh(all_fh, fh_dir, params)``；
         ``result["fh"] = all_fh``；verbose 打印耗时。
    * **阶段 2**（在所有 ``parts`` 下都会读取 FH 并创建目录，仅
      ``parts[0] <= 2`` 时拟合）：
      ``_nex_fit = fitpa_list[0].nex``；加载
      ``<out_dir>/fh/FH_nex{_nex_fit}.npy``；
      ``_fit_dir = <out_dir>/fit_nex{_nex_fit}``；
      对每个 ``fitpa`` 在 ``_fit_dir/dt{start}_{end}/`` 调
      ``do_fit_and_report(fh, _window_dir, fitpa, params, verbose=verbose)``
      （失败/状态由子函数写报告）。注意后续 ``fitpa.nex`` 不切换 FH 数组。
    * **阶段 3**（``parts[0] <= 3``）：
      1. 从每个窗口目录读 ``fit_dt{start}_{end}.npz`` 所有键，按
         ``fit_data[tag] = {name: array}`` 装配（用 ``with np.load`` 关闭
         文件）；
      2. 对每个窗口调 ``plot_para(fit_data[tag], window_dir, fitpa, params)``；
      3. 调 ``plot_para_cmp(fit_data, _fit_dir, params, fitpa_list)``；
      4. 若 ``bestfit_params`` 非空：按 ``dt_start/dt_end/nex`` 读取对应
         NPZ 的 ``c0``，用 ``_valid_fit_z(_bf_fit, ["c0"], Nz)`` 校验图形
         c0 与 chi2 字段，逐 z 计算 mean±sem(jackknife=False) 构建
         ``c0_data``；无可用 z 或 NPZ 异常则 ``_log_plot_skip``；有则加载
         ``fh/FH_nex{bf.nex}.npy`` 并调用
         ``plot_fh({bf.nex: _bf_fh}, <out_dir>/bestfit, params,
         c0_data=c0_data, band_t_range=(dt_start,dt_end))``。
    * 阶段 2 异常不会转成结果字段；调用方通过磁盘报告/NPZ 检查状态。
    """
    # 06 输出目录：<out_root>/<conf_short>/P<P>/{fh,bestfit,fit_nex*}
    out_dir = os.path.join(out_root, params.conf_short, f"P{params.P}")
    os.makedirs(os.path.join(out_dir, "fh"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "bestfit"), exist_ok=True)
    result = {"saved": []}

    # ---- 阶段 1：FH 变换 ----
    if parts[0] <= 1:
        _t0 = time.perf_counter()
        # 读取六个方向（pos/neg × x/y/z）的 ratio.npy；按 ave_dirs 顺序
        _ratios = [load_one_ratio(data_root, params.conf_short, params.P, d)
                   for d in params.ave_dirs]
        # 六方向等权平均，得到 FH 变换的输入 ratio_ave
        ratio_ave = np.mean(_ratios, axis=0)
        if verbose:
            print(f"ratio_ave shape: {ratio_ave.shape}")

        fh_dir = os.path.join(out_dir, "fh")
        all_fh = {}
        # 对 nex=0..nexmax 逐个计算 FH 并保存 FH_nex{nex}.npy
        for _nex in range(params.nexmax + 1):
            _fh_path = os.path.join(fh_dir, f"FH_nex{_nex}.npy")
            fh = compute_fh(ratio_ave, _fh_path, nex=_nex, verbose=verbose)
            all_fh[_nex] = fh
        result["saved"] += plot_fh(all_fh, fh_dir, params, verbose=verbose)
        result["fh"] = all_fh
        if verbose:
            print(f"    FH time: {time.perf_counter() - _t0:.2f}s\n")

    # ---- 阶段 2：拟合 ----
    # 阶段 2 只加载第一个 fitpa 的 nex 对应 FH 文件，供所有窗口共用
    _nex_fit = fitpa_list[0].nex
    fh = np.load(os.path.join(out_dir, "fh", f"FH_nex{_nex_fit}.npy"))
    if verbose:
        print(f"  loading FH (nex={_nex_fit}) shape: {fh.shape}")

    _fit_dir = os.path.join(out_dir, f"fit_nex{_nex_fit}")
    os.makedirs(_fit_dir, exist_ok=True)
    for _fitpa in fitpa_list:
        _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
        _window_dir = os.path.join(_fit_dir, _tag)
        os.makedirs(_window_dir, exist_ok=True)
        if parts[0] <= 2:
            do_fit_and_report(fh, _window_dir, _fitpa, params,
                              verbose=verbose)
        else:
            if verbose:
                print(f"  ==== skip fit ({_tag}) ====")

    # ---- 阶段 3：画图 ----
    if parts[0] <= 3:
        # 装配各拟合窗口 NPZ 为 {tag: {name: array}}，供单窗口与对比画图使用
        fit_data = {}
        for _fitpa in fitpa_list:
            _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
            with np.load(os.path.join(
                    _fit_dir, _tag, f"fit_{_tag}.npz")) as _fit_file:
                fit_data[_tag] = {
                    _name: _fit_file[_name] for _name in _fit_file.files
                }

        for _fitpa in fitpa_list:
            _tag = f"dt{_fitpa.dt_start}_{_fitpa.dt_end}"
            # 单窗口参数/chi2 vs z 图写到该窗口自己的 dt 目录
            result["saved"] += plot_para(fit_data[_tag],
                                         os.path.join(_fit_dir, _tag),
                                         _fitpa, params, verbose=verbose)
        # 多窗口对比图写到 fit_nex 根目录（文件名 {param}.png / chi2.png）
        result["saved"] += plot_para_cmp(fit_data, _fit_dir, params,
                                         fitpa_list, verbose=verbose)

        # bestfit: FH + c0 色带
        if bestfit_params:
            # bestfit 色带图：读指定窗口 c0，叠加到单 nex 的 FH 图上
            _bf = bestfit_params
            _bf_tag = f"dt{_bf['dt_start']}_{_bf['dt_end']}"
            _c0_data = {}
            _bf_path = os.path.join(
                _fit_dir, _bf_tag, f"fit_{_bf_tag}.npz")
            _bestfit_reason = "fit status is unavailable"
            try:
                with np.load(_bf_path) as _bf_fit:
                    _bf_c0 = np.asarray(_mapping_value(_bf_fit, "c0"))
                    if _bf_c0.ndim != 2:
                        _bestfit_reason = "c0 shape is invalid"
                    else:
                        _valid_z, _bestfit_reason = _valid_fit_z(
                            _bf_fit, ["c0"], _bf_c0.shape[1])
                        for _iz in params.z_list:
                            if _iz < _bf_c0.shape[1] and _valid_z[_iz]:
                                _mean = _bf_c0[:, _iz].mean()
                                _error = sem(_bf_c0[:, _iz],
                                             jackknife=False)
                                if np.isfinite(_mean) and np.isfinite(_error):
                                    _c0_data[_iz] = (_mean, _error)
            except (OSError, KeyError, TypeError, ValueError):
                _bestfit_reason = "bestfit NPZ state is missing or malformed"

            if not _c0_data:
                _log_plot_skip(
                    os.path.join(out_dir, "bestfit"),
                    _bestfit_reason,
                    verbose,
                )
            else:
                # 读取 bestfit nex 对应的 FH 数组；此处的缺失不会被上方 except 捕获
                _bf_fh = np.load(os.path.join(
                    out_dir, "fh", f"FH_nex{_bf['nex']}.npy"))
                result["saved"] += plot_fh(
                    {_bf["nex"]: _bf_fh}, os.path.join(out_dir, "bestfit"),
                    params, c0_data=_c0_data,
                    band_t_range=(_bf["dt_start"], _bf["dt_end"]),
                    verbose=verbose)
    return result
