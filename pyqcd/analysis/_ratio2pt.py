"""02_ratio：3pt/2pt 比值 R(z) 计算 + 逐 z 多参数拟合 + 画图（`pyqcd.analysis._ratio2pt`）
=========================================================================================

一、模块定位
------------
本模块独立实现参考脚本 ``refer/huangcl/02_ratio/code.py`` 的完整
``02_ratio`` 分析步：从 2pt 切片与三个胶子 OPE 矩阵元切片构造不相连 3pt/2pt
比值（含真空扣除）、做 jackknife/bootstrap 重采样，再对每个 z 用两态模型逐样本
拟合（支持多拟合窗口），最后输出 ratio/c0/chi2 图与拟合报告。核心数学步骤
（OPE 线性组合、相对时间平移、C3 因子化、重采样、真空扣除与除法、拟合/绘图）
同时被 ``_bare_matrix``（03_bare_matrix）复用，改动处需同步验证两个工作流。

二、物理公式、数据布局与约定
----------------------------
* **输入数据布局与读取**（``load_raw``）::

      {data_root}/{conf_name}/momsmear2z/{conf_id}/
          twopt_slice_pp_{Px<Px>Py<Py>Pz<Pz>}_eginphase2_Cg5g4_nopol_ss_conf{conf_id}.npy
      {data_root}/{conf_short}/zdir/{conf_id}/
          ops_mu{mu1}_nu{nu1}_dz{dz}_conf{conf_id}.npz["ops"]
          ops_mu3_nu{mu1}_dz{dz}_conf{conf_id}.npz["ops"]
          ops_mu3_nu{nu1}_dz{dz}_conf{conf_id}.npz["ops"]

  其中 ``tdir=(mu1, nu1)`` 默认 ``(0,1)``，``dz`` 默认 ``sampa.Nx``。
  2pt 切片形状 ``(Nt, Nt)``、complex；每个 OPE 形状 ``(Nx, Nt)``、complex。
  注意 ``momsmear2z`` 与 ``zdir`` 为硬编码目录名，当前函数不按方向参数化。

* **OPE 组合**（``ope_combine``）：输入三个 ``(Nconf, Nx, Nt)`` 数组，计算
  ``O = −O30 − O31 + 2·O01`` 并转置为 ``(Nconf, Nt, Nx)``（轴序 ``conf,
  tau, z``）。

* **相对时间与 C3 因子化**：对每个源时 ``ti ∈ [0, Nt)``：
  ``_corr2_rel[:, ti, :] = roll(_corr[:, :, ti], -ti, axis=1)[:, :dt_max]``；
  ``_ope_rel[:, ti, :, :] = roll(_ope, -ti, axis=1)[:, :dt_max, :]``；
  构造 ``_corr3[Nconf, Nt, dt_max, dt_max, Nx]``，仅在
  ``0 <= dtau <= dt < dt_max`` 的下三角块填充
  ``OPE_rel[..., dtau, :] * C2_rel[..., dt]``，其余为 0。
  * **后端自适应**：``xp = pyqcd.tools.get_backend()``；当 ``xp is np`` 时
    使用原双循环赋值（避免一次性巨型广播分配）；当后端为 cupy/torch 时
    用下三角 mask 的单次广播乘法，再经 ``_xp_to_np`` 转回 numpy。之后
    ``del`` 原始大数组并 ``gc.collect()``。``_corr3`` 在 Nconf=405 时约
    4.5 GB，是本模块最主要的中间内存热点。
  * **重采样**：``resample(_corr2_rel, jack, Nsample)``、
    ``resample(_ope_rel, jack, Nsample)``、``resample(_corr3, jack, Nsample)``
    同一 ``jack`` 语义与同一重采样轴（轴 0）；``jack=True`` 时输出
    delete-one jackknife 样本（样本轴长度 ``Nconf``，``Nsample`` 被忽略），
    ``jack=False`` 时输出 bootstrap 样本（长度 ``Nsample``）。
  * **真空扣除与比值**：
    ``corr3_disc = corr3 − corr2[:,:,:,None,None] · ope[:,:,None,:,:]``；
    ``ratio = mean_{ti}[(corr3_disc)/(corr2[:,:,:,None,None] + 1e-30)]``，
    最后取 ``real``；输出形状 ``(Nsample, dt_max, dt_max, Nx)``、float64
    （比分母加 ``eps=1e-30`` 防除零）。当 ``jack and Nconf < 2`` 时提前返回
    全 NaN 数组，形状 ``(Nconf, dt_max, dt_max, Nx)``、float64，作为统计
    不可辨识标记。

* **拟合模型与坐标**（``_disconnected.model_ratio``，形如
  ``R(dt, dtau) = c0 + c1·e^{−dE·dtau} + c1·e^{−dE·(dt−dtau)}``）。
  坐标列表由 ``fit_x_coor(fitpa)`` 生成:
  ``[(dt, dtau)]``，其中 ``dt ∈ [dt_start, dt_end]``、
  ``dtau ∈ [nex, dt−nex]``。校验要求三个字段为非布尔整数、``0 <= dt_start
  <= dt_end``、``nex >= 0`` 且 ``dt_start >= 2·nex``（保证每个 dt 的 dtau
  区间非空）。``FitParams.svdcut`` 默认 ``"auto"``（解析为 1e-12）；若
  ``fitpa.jacobian`` 为 ``None``，``do_fit_and_report`` 自动
  ``replace(fitpa, jacobian=model_ratio_jacobian)``（其键为 ``c0/c1/dE``，
  因此通常 ``p0`` 也只含这三键）；若提供自定义 Jacobian 则原样使用。
  拟合固定调用 ``fit(..., model_ratio, model_fitpa, jack)``，逐 z 独立做
  lsqfit 非线性拟合；``fitpa.prior`` 非空时 prior 优先。

* **拟合状态与产物**：每个 z 的拟合结果/状态由 ``fit_status_from_samples``
  与 ``fit_identifiability``（有效秩、样本秩、必需参数秩）归档；状态取值
  ``identifiable``/``prior_constrained`` 才能画 c0 色带与数值标题。``do_fit_and_report``
  写 ``<fit_dir>/1_fit_report.txt``（头部、逐 z 条件数/状态/秩、拟合对象、
  Summary Table、聚合状态）与 ``<fit_dir>/0_fit_data.npz``（参数/chi2 样本
  矩阵 ``(Nsample, Nx)`` + 状态/秩元数据）。

* **绘图约定**（``plot_ratio_fits``）：3 列子图网格展示 ``plotpa.z_list``
  中的 z；每个子图叠加 ``plotpa.dt_list`` 中的 dt（横坐标
  ``tau - dt/2``，误差棒 ``fmt="x"``），有效 z 画灰色 c0 色带（横跨
  ``plotpa.xlim``）；无效 z 仍画原始 ratio，但底部红字写
  ``fit unavailable: <reason>``。另输出 ``c0.png``（c0±sem vs z）与
  ``chi2.png``（chi2/dof 均值 vs z，带 y=1 参考线）。ratio 误差
  ``sem(ratio, jack)`` 沿样本轴计算；c0 误差仅对有效 z 用
  ``sem(para_c0[:, valid], jack)`` 计算；无效 z 的 c0/chi2 均值为 NaN。
  所有数组无额外物理单位换算（比值无量纲、时间/参数为格点单位）。

* **命名契约**（被 03_ana_ratio 读取）：ratio 文件
  ``ratio_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}.npy``；拟合目录
  ``fit_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}_tsep{dt_start}_{dt_end}_nex{nex}``。

三、公开 API 一览
-----------------
* ``SampleParams2pt``：样本/系综参数 dataclass 与属性 ``Nconf``。
* ``PlotParamsRatio``：画图参数 dataclass（z/dt 列表、坐标范围、配色）。
* ``ope_combine(ope01, ope30, ope31)``：OPE 线性组合并转置。
* ``load_raw(data_root, conf_id, sampa, tdir=(0,1), dz=None)``：读单个组态
  2pt 与三个 OPE。
* ``compute_ratio(data_root, sampa, jack, verbose=True)``：计算全部组态的
  重采样 ratio 数组。
* ``ratio_file_name(sampa)`` / ``fit_dir_name(sampa, fitpa, tag="fit")`` /
  ``fit_x_coor(fitpa)``：文件名、目录名与拟合坐标契约。
* ``do_fit_and_report(ratio, fitpa, sampa, fit_dir, jack, verbose=True)``：
  逐 z、逐样本拟合与报告/NPZ 写出，返回结果字典。
* ``plot_ratio_fits(ratio, fit_result, sampa, fitpa, plotpa, out_dir, jack,
  verbose=True)``：绘制 ``ratio.png`` / ``c0.png`` / ``chi2.png``。
* ``run_ratio2pt(data_root, out_root, sampa, fitpa_list, plotpa, jack=True,
  parts=(1, 3), verbose=True)``：02_ratio 全链入口（断点续跑）。
* 私有辅助：``_xp_to_np``、``_fit_status_by_z``、``_fit_reason_for_z``。

四、数据流与上下游
------------------
* **上游**：2pt 切片与胶子 OPE 由 ``pyqcd.operator``/蒸馏管线生成并归档；
  参数由工作流配置或 ``data/from-logs/logs/test0_ratio`` 等 makedata 构造。
* **下游产物**（输出根目录 ``<out_root>/<conf_short>/``）：
  * ``ratio_Pz*_Nsam*_dtmax*.npy``；
  * 每个 ``fitpa`` 的 ``fit_Pz*..._nex*/0_fit_data.npz``、
    ``1_fit_report.txt``、``ratio.png``、``c0.png``、``chi2.png``。
* **调用方/复用方**：``_bare_matrix`` 复用 ``ope_combine``/``_ratio_from_raw``
  概念与 ``do_fit_and_report``/``plot_ratio_fits``；``_ana_ratio`` 只读
  ratio 与拟合 NPZ 再画图；``pyqcd.pipeline`` 02 步与 ``stab1`` 真实数据
  脚本直接调用 ``run_ratio2pt``；``run_ratio2pt`` 的内部签名是
  test0_ratio（22 项断言）和回归检查的契约。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis._fitter import FitParams
    from pyqcd.analysis._ratio2pt import (
        PlotParamsRatio, SampleParams2pt, run_ratio2pt,
    )

    sampa = SampleParams2pt(
        conf_short="ens_a", conf_name="ens_a",
        conf_ids=[1000, 1001, 1002], Nt=72, Nx=24,
        Px=0, Py=0, Pz=2, Nsample=3, dt_max=12,
    )
    fitpa = FitParams(
        p0={"c0": 0.5, "c1": 0.5, "dE": 0.5},
        dt_start=7, dt_end=11, nex=1,
    )
    plotpa = PlotParamsRatio(z_list=[0, 2, 4], dt_list=[8, 9, 10])
    result = run_ratio2pt(
        "data_root", "out_root", sampa, [fitpa], plotpa,
        jack=True, parts=(1, 3), verbose=True,
    )
    print(result["ratio"].shape, result["saved"])

六、注意事项、边界与兼容约定
----------------------------
1. **``jackknife`` 与样本轴**：``jack=True`` 时 ``resample`` 输出长度
   ``Nconf`` 的 delete-one 样本；``Nsample`` 仅在 bootstrap
   （``jack=False``）时作为目标样本数。``do_fit_and_report`` 强制
   ``ratio.shape[0] == sampa.Nsample``，因此 jackknife 场景通常需设
   ``Nsample == Nconf``；不相等会在拟合前抛 ``ValueError``。若
   ``jack and Nconf < 2``，``compute_ratio`` 故意返回全 NaN 且样本轴为
   ``Nconf``，``do_fit_and_report`` 对应分支也要求该形状与 ``Nsample`` 匹配，
   并保留 ``statistically_unidentifiable`` 状态与原因，不把 NaN 送进严格
   ``fit``。
2. **维度校验**：``do_fit_and_report`` 要求 ratio 为四维
   ``(Nsample, dt, dtau, z)``、z 轴长度 ``>= sampa.Nx``、``dt_end <
   ratio.shape[1]``、所有坐标 ``dtau`` 在 ``[0, ratio.shape[2])`` 内；
   违反分别抛 ``ValueError``。``fit_x_coor`` 对非整数/布尔、
   ``dt_end < dt_start``、``nex < 0``、``dt_start < 2·nex`` 抛
   ``ValueError``。
3. **模型参数键**：``model_ratio``/``model_ratio_jacobian`` 只使用
   ``c0, c1, dE``；默认解析 Jacobian 键集合必须与 ``p0`` 完全一致，否则
   ``fit`` 的模型 Jacobian 可辨识性门抛 ``ValueError``。若提供
   ``fitpa.jacobian`` 则不再替换，需与自定义模型/参数一致。
4. **后端差异与异常**：C3 构造对 numpy 与 cupy/torch 走不同分支但数学
   等价（下三角 ``dtau<=dt``）；cupy/torch 分支通过 ``_xp_to_np`` 尝试
   ``np.asarray``，失败时回退 ``torch.as_tensor(x).detach().cpu().numpy()``
   （若环境无 torch 或对象无法转换则异常向上传播）。``del`` 与
   ``gc.collect()`` 仅释放局部中间数组，不改变返回结果。
5. **报告/状态兼容**：``_fit_status_by_z`` 优先读 ``fit_status_by_z``；缺失
   时回退聚合 ``fit_status`` 并广播到所有 z；两者都缺失或长度不符时返回
   全 ``unavailable``。``_fit_reason_for_z`` 类似优先逐 z 原因数组，空串或
   越界回退聚合 ``fit_reason``，缺失/非标量返回
   ``"central fit status is unavailable"``。``do_fit_and_report`` 中每个 z
   的 fit_status/reason 来自 ``fit_status_from_samples``；Summary Table 的
   行有效条件是状态显式可辨识且 ``chi2`` 列全有限（并据此格式化参数均值/
   误差，无效列 N/A）。
6. **绘图边界**：``PlotParamsRatio.plot_z`` 当前未被 ``plot_ratio_fits``
   使用（实际由 ``z_list`` 决定面板与 ``dt_list`` 决定叠加曲线），保留字段
   为兼容旧配置。``z_list`` 中若含 ``z >= Nx`` 会索引越界；``z_list``
   为空时 ``n_rows=ceil(0/3)=0``，matplotlib 创建子图可能报错。无效 z 的
   c0/chi2 为 NaN，所以 ``c0.png``/``chi2.png`` 上该 z 显示空点/NaN
   误差；面板内仍画 ratio 曲线并标注跳过原因。
7. **画图输出目录**：``plot_ratio_fits`` 与 ``do_fit_and_report`` 都不创建
   ``out_dir``/``fit_dir``；由 ``run_ratio2pt`` 统一 ``os.makedirs(...,
   exist_ok=True)``。直接调用时需预先建目录。
8. **``run_ratio2pt`` 断点续跑**：仅检查 ``parts[0]``：``<=1`` 重算 ratio；
   ``<=2`` 重算各窗口拟合；``<=3`` 重画图。跳过阶段会分别读取
   ``ratio_*.npy`` 与各窗口 ``0_fit_data.npz``，文件缺失抛
   ``FileNotFoundError``/``OSError``。返回字典键：``ratio``、``saved``
   （列表，追加绘图路径），以及当 ``fitpa_list`` 非空时的
   ``fit_results``（键为完整 ``fit_dir_name`` 字符串，含 ``fit_`` 前缀与
   ``nex``）。``fitpa_list`` 为空时不会出现 ``fit_results``。
9. **文件名不可随意改动**：``_ana_ratio`` 的 ``ratio_file_name``/
   ``fit_dir_name`` 与本模块读端命名必须保持逐字一致；``fit_dir_name`` 的
   ``tag`` 仅影响目录前缀（默认 ``fit``），``nex`` 参与拟合坐标与报告标题。
10. **性能提示**：numpy 分支刻意用双循环而非全广播，以避免比计算本身更
    大的临时数组分配；若在 GPU 后端请确认 ``_xp_to_np`` 搬运只发生一次且
    下游重采样前已回到 numpy。重采样后的大数组同样会 ``del`` 并触发
    ``gc.collect()``，但进程峰值内存仍主要来自 ``_corr3``。
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ._disconnected import (aggregate_fit_statuses, cov_mat,
                            fit_status_from_samples, model_ratio,
                            model_ratio_jacobian, resample, sem)
from ._fitter import (FitParams, covariance_effective_rank,
                      covariance_sample_rank, fit, fit_identifiability,
                      fit_report_lines, make_summary_table)
from ..tools import get_backend


def _xp_to_np(x):
    """将任意后端数组转换为 numpy 数组（内部辅助）。

    Parameters
    ----------
    x : array-like
        输入数组（可能为 numpy、cupy 或 torch 张量）。

    Returns
    -------
    np.ndarray
        优先 ``np.asarray(x)`` 的结果；若该调用抛任意 ``Exception``，则
        退回到 ``import torch; torch.as_tensor(x).detach().cpu().numpy()`。

    Raises
    ------
    ImportError
        当 ``np.asarray`` 路径失败且环境没有 ``torch`` 时由 import 抛出。
    TypeError / RuntimeError
        ``torch.as_tensor(x)`` 无法转换该对象时由 torch 抛出。

    Notes
    -----
    仅用于 C3 GPU/其它后端分支的结果搬回 numpy，供后续
    ``resample``/gvar 等 numpy 路径使用；转换后会立即 ``del`` 原始大数组。
    对于需要梯度/设备转移的 torch 张量使用 ``detach().cpu()``。
    """
    try:
        return np.asarray(x)
    except Exception:
        import torch as _th
        return _th.as_tensor(x).detach().cpu().numpy()


@dataclass
class SampleParams2pt:
    """02_ratio 工作流的数据读取与输出命名参数（``@dataclass``）。

    Attributes
    ----------
    conf_short : str
        系综短标识；用于 OPE 子目录 ``<conf_short>/zdir/...`` 与输出根目录
        ``<out_root>/<conf_short>/``。
    conf_name : str
        系综长名称；用于 2pt 切片路径 ``<conf_name>/momsmear2z/...``。
    conf_ids : list
        组态编号列表；其顺序即 ``compute_ratio`` 中数组第 0 轴顺序，
        ``Nconf = len(conf_ids)``。
    Nt : int
        时间方向格点数；2pt 切片形状 ``(Nt, Nt)``、相对时间循环范围。
    Nx : int
        空间（z）方向格点数；OPE 切片形状 ``(Nx, Nt)``、ratio 最后一维、
        拟合 z 循环数及默认 ``dz``。
    Px, Py, Pz : int
        动量分量；用于 2pt 文件名标签
        ``Px<Px>Py<Py>Pz<Pz>`` 与 ratio 文件名/标题。
    Nsample : int
        重采样样本数；bootstrap 输出样本数，同时也是
        ``do_fit_and_report`` 对 ``ratio.shape[0]`` 的期望值。jackknife
        模式下 ``resample`` 返回 ``Nconf`` 个样本，通常应令
        ``Nsample == Nconf``。
    dt_max : int
        ``t_sep`` 方向最大长度；用于相对时间截断、ratio 数组列数、
        ``ratio_file_name`` 与 ``fit_dir_name``。

    Notes
    -----
    本类无校验逻辑；输入数组形状与字段不一致时通常由
    ``compute_ratio``/``do_fit_and_report`` 的切片或显式校验抛错。
    """

    conf_short: str
    conf_name: str
    conf_ids: list
    Nt: int
    Nx: int
    Px: int
    Py: int
    Pz: int
    Nsample: int
    dt_max: int

    @property
    def Nconf(self):
        """返回组态数量 ``len(self.conf_ids)``。

        Returns
        -------
        int
            配置编号列表长度。

        Notes
        -----
        用于 ``compute_ratio`` 的 ``jack and Nconf < 2`` 保护、预分配数组第 0 轴
        长度及 ``do_fit_and_report`` 的 jackknife 边界分支；不检查 conf_ids
        重复性。
        """
        return len(self.conf_ids)


@dataclass
class PlotParamsRatio:
    """ratio/c0/chi2 绘图参数（``@dataclass``）。

    Attributes
    ----------
    plot_z : int, default 2
        兼容字段；当前 ``plot_ratio_fits`` 未使用（实际按 ``z_list`` 逐 z
        画子图）。
    dt_list : list[int], default ``list(range(6, 13))``
        ratio 子图中要叠加的 ``t_sep`` 列表；每个 dt 画
        ``tau=0..dt`` 的误差棒（横坐标 ``tau-dt/2``）。
    z_list : list[int], default ``list(range(0, 24, 4))``
        子图面板对应的 z 列表；也决定 ratio.png 输出哪些 z 面板（每面板
        3 列布局）。
    xlim : list[float], default ``[-7, 7]``
        ratio 子图与 `plot_single_errbar` 无直接共用：此处用于 ratio 子图
        横轴及 Fit c0 色带横向范围。
    ylim : list[float], default ``[-0.1, 1.0]``
        ratio 子图纵轴范围。
    c0_ylim : list[float], default ``[-0.2, 1.0]``
        ``c0.png`` 纵轴范围（``plot_single_errbar(..., ylim=...)``）。
    colors : list[str], default 10 色十六进制列表
        每个 dt 曲线颜色循环（``plot_ratio_fits`` 使用）。

    Notes
    -----
    所有字段无校验；``z_list`` 元素需在 ``[0, Nx)`` 内，否则
    ``plot_ratio_fits`` 索引越界；``colors`` 不应为空（取模会除零）。
    """

    plot_z: int = 2
    dt_list: list = field(default_factory=lambda: list(range(6, 13)))
    z_list: list = field(default_factory=lambda: list(range(0, 24, 4)))
    xlim: list = field(default_factory=lambda: [-7, 7])
    ylim: list = field(default_factory=lambda: [-0.1, 1.0])
    c0_ylim: list = field(default_factory=lambda: [-0.2, 1.0])
    colors: list = field(default_factory=lambda: [
        "#b3d9ff", "#c7e9c0", "#fdd49e", "#d4b9da", "#99d8c9",
        "#6baed6", "#41ab5d", "#ef6548", "#8856a7", "#08306b",
    ])


def ope_combine(ope01, ope30, ope31):
    """组合三个胶子 OPE 分量为物理线性组合并转置到 ``(conf, tau, z)``。

    Parameters
    ----------
    ope01, ope30, ope31 : np.ndarray, shape (Nconf, Nx, Nt)
        三个 OPE 切片数组（第 1 轴空间 z，第 2 轴时间 tau），通常为复数。

    Returns
    -------
    np.ndarray, shape (Nconf, Nt, Nx)
        ``(−ope30 − ope31 + 2·ope01).transpose(0, 2, 1)``。

    Raises
    ------
    ValueError
        三数组形状不可广播时由 numpy 运算抛出；本函数不显式校验。

    Notes
    -----
    组合系数来自 02_ratio 的胶子 OPE 定义；转置后第 1 轴（``Nt``）作为
    相对时间平移/求和的时间轴，第 2 轴（``Nx``）为 z。``_bare_matrix``
    也通过同一 ``ope_combine`` 复用该组合。
    """
    return (-ope30 - ope31 + 2 * ope01).transpose(0, 2, 1)


def load_raw(data_root, conf_id, sampa: SampleParams2pt, tdir=(0, 1),
             dz=None):
    """读取单个组态的 2pt 切片与三个 OPE 分量。

    Parameters
    ----------
    data_root : str
        输入数据根目录。
    conf_id : int / str
        组态编号。
    sampa : SampleParams2pt
        提供 ``conf_name``、``conf_short``、``Px/Py/Pz`` 与 ``Nx``。
    tdir : tuple[int, int], default (0, 1)
        OPE 指标 ``(mu1, nu1)``；决定三个文件中的指标组合：
        ``ops_mu{mu1}_nu{nu1}``、``ops_mu3_nu{mu1}``、``ops_mu3_nu{nu1}``。
    dz : int | None, default None
        OPE 文件中的 ``dz`` 参数；``None`` 时使用 ``sampa.Nx``（注意
        ``dz = dz or sampa.Nx``，传入 0 也会回退为 ``Nx``）。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(corr, ope01, ope30, ope31)``：
        * ``corr``：``np.load`` 读取的 2pt 切片，形状 ``(Nt, Nt)``、complex；
        * 三个 OPE：``npz["ops"]``，每个形状 ``(Nx, Nt)``、complex。

    Raises
    ------
    FileNotFoundError / OSError
        任一文件不存在或不可读时由 ``np.load`` 抛出。
    KeyError
        OPE npz 文件缺少 ``"ops"`` 键时由下标访问抛出。

    Notes
    -----
    路径模板固定为
    ``<data_root>/<conf_name>/momsmear2z/<conf_id>/
    twopt_slice_pp_{Px}{Py}{Pz}_...`` 与
    ``<data_root>/<conf_short>/zdir/<conf_id>/ops_*_dz{dz}_conf{id}.npz``；
    ``momsmear2z`` 与 ``zdir`` 当前为硬编码约定（02_ratio 默认 z 方向）。
    """
    # dz 默认取空间尺寸 Nx；注意 0 也会回退为 Nx（原实现用 or）
    dz = dz or sampa.Nx
    mom = f"Px{sampa.Px}Py{sampa.Py}Pz{sampa.Pz}"
    corr_path = os.path.join(
        data_root, sampa.conf_name, "momsmear2z", str(conf_id),
        f"twopt_slice_pp_{mom}_eginphase2_Cg5g4_nopol_ss_conf{conf_id}.npy")
    ope_dir = os.path.join(data_root, sampa.conf_short, "zdir", str(conf_id))
    # 三个 OPE 文件按 tdir 的指标组合读取：mu1nu1、mu3nu1、mu3nu1 变体
    mu1, nu1 = tdir
    ope01 = np.load(os.path.join(
        ope_dir, f"ops_mu{mu1}_nu{nu1}_dz{dz}_conf{conf_id}.npz"))["ops"]
    ope30 = np.load(os.path.join(
        ope_dir, f"ops_mu3_nu{mu1}_dz{dz}_conf{conf_id}.npz"))["ops"]
    ope31 = np.load(os.path.join(
        ope_dir, f"ops_mu3_nu{nu1}_dz{dz}_conf{conf_id}.npz"))["ops"]
    return np.load(corr_path), ope01, ope30, ope31


def compute_ratio(data_root, sampa: SampleParams2pt, jack: bool,
                  verbose=True) -> np.ndarray:
    """读取全部组态并计算重采样后的 3pt/2pt ratio 数组。

    Parameters
    ----------
    data_root : str
        输入数据根目录。
    sampa : SampleParams2pt
        提供组态列表、尺寸、动量、``Nsample`` 与 ``dt_max``。
    jack : bool
        ``True`` 使用 delete-one jackknife 重采样；``False`` 使用 bootstrap
        （样本数 ``sampa.Nsample``）。
    verbose : bool, default True
        是否打印加载进度、shape、Nconf<2 提示与结束标记。

    Returns
    -------
    np.ndarray, shape (Nsample_out, dt_max, dt_max, Nx), dtype float64
        比值实部数组；``Nsample_out`` 在 jackknife 为 ``Nconf``、在
        bootstrap 为 ``sampa.Nsample``。若 ``jack and sampa.Nconf < 2``，
        提前返回全 NaN 数组，形状 ``(Nconf, dt_max, dt_max, Nx)``。

    Raises
    ------
    FileNotFoundError / OSError / KeyError
        输入文件缺失或 npz 无 ``ops`` 时传播。
    ValueError
        输入数组尺寸与 ``sampa`` 不一致（如 2pt 不是期望的 Nt 维、OPE
        切片越界）时由数组赋值/广播抛出。

    Notes
    -----
    计算链：
    1. 预分配 ``_corr (Nconf,Nt,Nt)`` 与三个 OPE ``(Nconf,Nx,Nt)``，
       逐组态调用 ``load_raw``；
    2. ``_ope = ope_combine(OPE01, OPE30, OPE31)`` → ``(Nconf,Nt,Nx)``；
    3. 对 ``ti ∈ [0,Nt)`` 以 ``np.roll(..., -ti, axis=1)`` 得相对时间
       ``_corr2_rel (Nconf,Nt,dt_max)`` 与 ``_ope_rel
       (Nconf,Nt,dt_max,Nx)``；
    4. 构造下三角 C3 ``_corr3[Nconf,Nt,dt_max,dt_max,Nx]``：
       numpy 后端用 ``dt/dtau`` 双循环，其它后端（cupy/torch）用
       ``tril`` 掩码单次广播后经 ``_xp_to_np`` 转回 numpy；显式 ``del`` 与
       ``gc.collect()`` 释放中间数组；
    5. 分别 ``resample`` 2pt、OPE、C3 到同一重采样轴；
    6. 真空扣除 ``corr3_disc = corr3 − corr2·OPE``，再
       ``mean(axis=1)[corr3_disc / (corr2 + 1e-30)]`` 并取 ``.real``。
    * 当 ``jack and Nconf < 2`` 时，带注释进入保护分支并输出全 NaN，不调用
      ``resample``/``fit``；该函数本身不抛异常提示。
    """
    if verbose:
        print("==================== compute ratio start ====================")

    _corr = np.zeros((sampa.Nconf, sampa.Nt, sampa.Nt), dtype=complex)
    _ope_01 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)
    _ope_30 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)
    _ope_31 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)

    for i, conf_id in enumerate(sampa.conf_ids):
        c, o01, o30, o31 = load_raw(data_root, conf_id, sampa)
        _corr[i] = c
        _ope_01[i] = o01
        _ope_30[i] = o30
        _ope_31[i] = o31
    if verbose:
        print("load finish")
        print("2pt shape:", _corr.shape)
        print("ope shape:", _ope_01.shape)

    if jack and sampa.Nconf < 2:
        if verbose:
        # 统计边界：Nconf<2 无法构造 delete-one jackknife 样本，返回全 NaN 标记
            print("Nconf<2: delete-one jackknife is statistically unidentifiable")
            print("==================== compute ratio end ====================")
        return np.full(
            (sampa.Nconf, sampa.dt_max, sampa.dt_max, sampa.Nx),
            np.nan,
            dtype=np.float64,
        )

    # 组合 3 个 OPE 分量并转置为 (Nconf, tau, z)，供相对时间平移
    _ope = ope_combine(_ope_01, _ope_30, _ope_31)   # (Nconf, tau, z)

    _corr2_rel = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max), dtype=complex)
    _ope_rel = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max, sampa.Nx),
                        dtype=complex)
    # 对每个源时 ti：2pt 与 OPE 沿时间轴 roll(-ti) 并截取 dt_max，构造相对时间
    for ti in range(sampa.Nt):
        corr2_shift = np.roll(_corr[:, :, ti], shift=-ti, axis=1)
        _corr2_rel[:, ti, :] = corr2_shift[:, :sampa.dt_max]
        ope_shift = np.roll(_ope, shift=-ti, axis=1)
        _ope_rel[:, ti, :, :] = ope_shift[:, :sampa.dt_max, :]

    # C3 = C2×OPE（不相连因子化）：_corr3[Nconf,Nt,dt_max(_dt),dt_max(_dtau),Nx]，
    # 仅 _dtau<=_dt 非零（与原双循环一致）。该中间数组在 Nconf=405 时约 4.5 GB，
    # 是分析链唯一的大计算/内存热点：经 pyqcd 后端切换上 GPU。
    #   - CPU(numpy)：保留原双循环（实测比全广播更快，避免 4.5GB 大广播分配开销）
    #   - GPU(cupy/torch)：向量化单核广播（一次大核，远优于 400 次小核启动）
    # C3 构造按后端分支：numpy 用双循环省内存，cupy/torch 用下三角广播单核
    xp = get_backend()
    # numpy 分支：仅填充 dtau<=dt 的下三角块，避免一次性大广播分配
    if xp is np:
        _corr3 = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max,
                           sampa.dt_max, sampa.Nx), dtype=complex)
        for _dt in range(sampa.dt_max):
            for _dtau in range(_dt + 1):
                _corr3[:, :, _dt, _dtau, :] = (
                    _ope_rel[:, :, _dtau, :] * _corr2_rel[:, :, _dt][:, :, None])
    else:
        # GPU/torch 分支：一次广播 + 下三角 mask，随后搬回 numpy 并释放设备/大数组
        mask = xp.tril(xp.ones((sampa.dt_max, sampa.dt_max)))  # 下三角：_dtau<=_dt
        _corr3 = (xp.asarray(_ope_rel)[:, :, None, :, :]
                  * xp.asarray(_corr2_rel)[:, :, :, None, None]) \
            * mask[None, None, :, :, None]
        _corr3 = _xp_to_np(_corr3)

    del _corr, _ope, _ope_30, _ope_31, _ope_01
    gc.collect()

    # 三组相关数组使用同一 jack/重采样轴：jackknife 输出 Nconf 个样本，bootstrap 输出 Nsample 个
    corr2 = resample(_corr2_rel, jack, sampa.Nsample)
    ope = resample(_ope_rel, jack, sampa.Nsample)
    corr3 = resample(_corr3, jack, sampa.Nsample)

    del _corr2_rel, _ope_rel, _corr3
    gc.collect()

    # 真空扣除：减去 factorized C2·OPE 项；前导轴 sample，其后 time/dt/dtau/z
    corr3_disc = corr3 - corr2[:, :, :, None, None] * ope[:, :, None, :, :]
    # 除零保护：分母加极小 eps，避免 C2 为零时产生 inf/nan 污染平均
    eps = 1e-30   # 除零保护（与 _disconnected.py 一致）
    # 对相对时间（源时）轴 axis=1 求均值，取实部得到 (Nsample, dt_max, dt_max, Nx)
    ratio = np.mean(corr3_disc / (corr2[:, :, :, None, None] + eps), axis=1)
    ratio = ratio.real
    if verbose:
        print("ratio shape:", ratio.shape)
        print("==================== compute ratio end ====================")
    return ratio


def ratio_file_name(sampa: SampleParams2pt) -> str:
    """返回 02_ratio 的 ratio 文件名（写端/读端契约）。

    Parameters
    ----------
    sampa : SampleParams2pt
        使用 ``Pz``、``Nsample``、``dt_max``。

    Returns
    -------
    str
        ``"ratio_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}.npy"``。

    Notes
    -----
    必须与 ``_ana_ratio.ratio_file_name`` 完全一致；保存位置由
    ``run_ratio2pt`` 拼为 ``<out_root>/<conf_short>/<该文件名>``。
    """
    return (f"ratio_Pz{sampa.Pz}_Nsam{sampa.Nsample}"
            f"_dtmax{sampa.dt_max}.npy")


def fit_dir_name(sampa: SampleParams2pt, fitpa: FitParams, tag: str = "fit") -> str:
    """返回 02_ratio 单个拟合窗口的目录名（写端/读端契约）。

    Parameters
    ----------
    sampa : SampleParams2pt
        使用 ``Pz``、``Nsample``、``dt_max``。
    fitpa : FitParams
        使用 ``dt_start``、``dt_end``、``nex``。
    tag : str, default "fit"
        目录前缀标签（默认 ``"fit"``；测试或自定义运行可传入其它 tag）。

    Returns
    -------
    str
        ``"{tag}_Pz{Pz}_Nsam{Nsample}_dtmax{dt_max}_tsep{dt_start}_{dt_end}_nex{nex}"``。

    Notes
    -----
    必须与 ``_ana_ratio.fit_dir_name`` 保持一致；``fit_dir_name`` 的结果也
    作为 ``run_ratio2pt`` 返回的 ``fit_results`` 字典键。
    """
    return (f"{tag}_Pz{sampa.Pz}_Nsam{sampa.Nsample}_dtmax{sampa.dt_max}"
            f"_tsep{fitpa.dt_start}_{fitpa.dt_end}_nex{fitpa.nex}")


def fit_x_coor(fitpa: FitParams) -> list:
    """生成 02_ratio 拟合坐标列表 ``[(dt, dtau), ...]``。

    Parameters
    ----------
    fitpa : FitParams
        使用 ``dt_start``、``dt_end``、``nex``；三者必须是非布尔整数
        （``int``/``np.integer``）。

    Returns
    -------
    list[tuple[int, int]]
        按 ``dt`` 从 ``dt_start`` 到 ``dt_end``（含端点）、对每个 dt 按
        ``dtau`` 从 ``nex`` 到 ``dt−nex``（含端点）排列的坐标对；即
        ``[(dt, dtau) for dt in range(dt_start, dt_end+1)
        for dtau in range(nex, dt-nex+1)]``。

    Raises
    ------
    ValueError
        字段为布尔/非整数；或 ``dt_start < 0`` 或 ``dt_end < dt_start``；
        或 ``nex < 0``；或 ``dt_start < 2*nex``（会导致某些 dt 的 dtau
        区间为空/反向）。

    Notes
    -----
    坐标顺序决定 ``do_fit_and_report`` 中 ``sub_sample`` 的列顺序，且必须
    与 ``model_ratio``/``model_ratio_jacobian`` 对 ``(dt, dtau)`` 的解包
    一致。``nex`` 同时表示两端各去掉的 τ 点数。
    """
    for name, value in (("dt_start", fitpa.dt_start),
                        ("dt_end", fitpa.dt_end), ("nex", fitpa.nex)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))):
            raise ValueError(f"{name} 必须是非布尔整数")
    if fitpa.dt_start < 0 or fitpa.dt_end < fitpa.dt_start:
        raise ValueError("须满足 0 <= dt_start <= dt_end")
    if fitpa.nex < 0:
        raise ValueError("nex 必须非负")
    if fitpa.dt_start < 2 * fitpa.nex:
        raise ValueError("dt_start 必须满足 dt_start >= 2*nex")
    # 坐标顺序：dt 外层、dtau 内层；dtau 范围 [nex, dt-nex]
    return [(dt, dtau)
            for dt in range(fitpa.dt_start, fitpa.dt_end + 1)
            for dtau in range(fitpa.nex, dt - fitpa.nex + 1)]


def do_fit_and_report(ratio, fitpa: FitParams, sampa: SampleParams2pt,
                      fit_dir: str, jack: bool, verbose=True) -> dict:
    """对每个 z、每个重采样样本拟合比值模型，写出报告与 NPZ 并返回结果。

    Parameters
    ----------
    ratio : np.ndarray, shape (Nsample, dt, dtau, z)
        重采样 ratio 实数组；``ratio.shape[0]`` 必须等于
        ``sampa.Nsample``，``z`` 轴长度至少 ``sampa.Nx``。
    fitpa : FitParams
        拟合模型参数：``p0``（模型 ``c0/c1/dE``）、``dt_start/dt_end/nex``、
        ``svdcut``、``prior``、``jacobian``。若 ``jacobian is None`` 则
        自动设置为 ``model_ratio_jacobian``。
    sampa : SampleParams2pt
        提供 ``Nconf``、``Nsample``、``Nx``、``Pz``、``conf_short`` 与
        文件名/标题所需信息。
    fit_dir : str
        拟合输出目录（须已存在）；写
        ``0_fit_data.npz`` 与 ``1_fit_report.txt``。
    jack : bool
        jackknife 语义开关；传给 ``fit(..., jackknife=jack)`` 及
        ``sem(..., jack)``，并触发 ``Nconf<2`` 保护分支。
    verbose : bool, default True
        是否打印逐 z 状态/参数/耗时/写文件提示。

    Returns
    -------
    dict
        包含：
        * ``{param_name: ndarray(Nsample, Nx)}`` 与
          ``"chi2": ndarray(Nsample, Nx)``（每样本拟合参数与 ``chi2/dof``，
          无效处 NaN）；
        * ``"fit_status"``（聚合字符串）、``"fit_status_by_z"``（长度 Nx
          字符串数组）、``"fit_reason"``、``"fit_reason_by_z"``；
        * ``"condition_number"``（长度 Nx）、``"effective_rank"``、
          ``"sample_rank"``（Nx int64）、``"required_rank"``（标量 int64）。

    Raises
    ------
    ValueError
        ratio 非四维、样本轴≠Nsample、z 轴短于 Nx、``fit_x_coor`` 校验
        失败、``dt_end`` 超出 ratio 的 dt 轴，或任一拟合坐标的 ``dtau``
        超出 ratio 的 dtau 轴；``fit`` 内部可辨识性/模型参数不符也抛
        ``ValueError``。
    RuntimeError / np.linalg.LinAlgError
        ``fit`` 内解析 Jacobian/协方差/数值异常。
    OSError
        输出文件无法写入。

    Notes
    -----
    1. ``x_coor = fit_x_coor(fitpa)``；``Ndata=len(x_coor)``；
       预分配样本结果矩阵 ``(Nsample, Nx)`` 与元数据数组。
    2. 逐 ``z ∈ [0, Nx)``：
       * ``sub_sample[:, i] = ratio[:, dt, dtau, z]``；
       * 收集 ``has_prior = prior 非空``；
       * 若 ``jack and sampa.Nconf < 2``：不调用 ``fit``，构造零协方差、
         ``cond=inf``、有效秩/样本秩 0，仍通过
         ``fit_status_from_samples`` 得到 ``statistically_unidentifiable``
         及原因（结果全 NaN）；否则调用
         ``fit(sub_sample, x_coor, model_ratio, model_fitpa, jack)``，再以
         ``covariance_effective_rank``/``covariance_sample_rank`` 与
         ``fit_identifiability`` 计算门控，并用
         ``fit_status_from_samples(..., has_prior=has_prior,
         failure_reason=...)`` 得状态/原因；
       * 写入结果矩阵与逐 z 元数据；verbose 打印状态、参数均值±sem 与 chi2。
       * 报告追加该 z 的条件数、状态、有效/样本/必需秩、跳过原因（非
         ``identifiable``/``prior_constrained`` 时）、
         ``_last_fit.format(maxline=True)``。
    3. 报告追加 Summary Table：行有效条件为
       ``fit_status_by_z[z] in ("identifiable","prior_constrained")`` 且
       ``chi2[:, z]`` 全有限；有效则显示参数 ``mean(sem*1e3 取整)`` 与
       ``chi2`` 均值（``:.2g``），否则整行 N/A。
    4. ``aggregate_fit_statuses`` 聚合逐 z 状态/原因并插到报告头部
       （``report_lines.insert(5/6, ...)``）。
    5. 元数据与样本矩阵一起写入 ``0_fit_data.npz``，报告写入
       ``1_fit_report.txt``，返回合并后的字典（``fit_metadata`` 与样本数组
       同一层级）。本函数**不创建** ``fit_dir``。
    6. 若 ``jack=True`` 且 ``Nconf<2``，ratio 预期来自
       ``compute_ratio`` 的 NaN 形状；该分支要求 ratio.shape[0] 与
       ``sampa.Nsample`` 一致，否则仍在入口形状校验阶段抛 ``ValueError``。
    """
    if verbose:
        print("==================== do_fit start ====================")

    ratio = np.asarray(ratio)
    if ratio.ndim != 4:
        raise ValueError("ratio 必须为 (Nsample, dt, dtau, z) 四维数组")
    if ratio.shape[0] != sampa.Nsample:
        raise ValueError("ratio 的样本轴必须等于 sampa.Nsample")
    if ratio.shape[3] < sampa.Nx:
        raise ValueError("ratio 的 z 轴短于 sampa.Nx")
    # 生成并校验拟合坐标 (dt,dtau)；Ndata 为每个 z 的观测点数
    x_coor = fit_x_coor(fitpa)
    if fitpa.dt_end >= ratio.shape[1]:
        raise ValueError("dt_end 超出 ratio 的 dt 轴")
    if any(dtau < 0 or dtau >= ratio.shape[2]
           for _dt, dtau in x_coor):
        raise ValueError("拟合窗口的 dtau 超出 ratio 轴范围")
    Ndata = len(x_coor)
    param_names = list(fitpa.p0.keys())

    all_fit_result = {name: np.full((sampa.Nsample, sampa.Nx), np.nan)
                      for name in param_names + ["chi2"]}
    all_cond = np.zeros(sampa.Nx)
    fit_status_by_z = ["statistically_unidentifiable"] * sampa.Nx
    # 原因先保持为 Python 字符串直到序列化，避免未来逐 z 的
    # 实际可辨识性诊断信息被定长数组静默截断。
    fit_reason_by_z = [""] * sampa.Nx
    effective_rank_by_z = np.zeros(sampa.Nx, dtype=np.int64)
    sample_rank_by_z = np.zeros(sampa.Nx, dtype=np.int64)
    required_rank = len(param_names)
    # 默认使用 model_ratio 的闭式 Jacobian（键 c0/c1/dE）；若已提供则沿用
    model_fitpa = (
        fitpa if fitpa.jacobian is not None
        else replace(fitpa, jacobian=model_ratio_jacobian)
    )

    report_lines = fit_report_lines(
        f"Fit Report: {sampa.conf_short}", {
            "t_sep range": f"[{fitpa.dt_start}, {fitpa.dt_end}]",
            "nex": fitpa.nex,
            "Nsample": sampa.Nsample,
            "jackknife": jack,
        })

    for _z in range(sampa.Nx):
        t0_fit = time.perf_counter()
        sub_sample = np.zeros((sampa.Nsample, Ndata))
        for i, (dt, dtau) in enumerate(x_coor):
            sub_sample[:, i] = ratio[:, dt, dtau, _z]

        # prior 非空时 fit 优先使用 prior，状态也会归为 prior_constrained
        has_prior = fitpa.prior is not None and len(fitpa.prior) > 0
        _fit_result = {
            name: np.full(sampa.Nsample, np.nan)
            for name in param_names + ["chi2"]
        }
        # 与 compute_ratio 的 NaN 形状一致：不把全 NaN 样本送入严格 fit，仅记录不可辨识状态
        if jack and sampa.Nconf < 2:
            # compute_ratio 在 Nconf<2 时会故意返回 NaN 形状。
            # 保留该统计状态标记，同时不把刻意构造的非有限样本
            # 送进严格 fit API。
            _cov = np.zeros((Ndata, Ndata), dtype=np.float64)
            _cond = np.inf
            _last_fit = None
            effective_rank = 0
            sample_rank = 0
            fit_reason = (
                f"Nconf={sampa.Nconf} cannot support delete-one "
                "jackknife covariance"
            )
            fit_status, fit_reason, _ = fit_status_from_samples(
                _fit_result, _last_fit, has_prior=has_prior,
                failure_reason=fit_reason)
        else:
        # 对当前 z 的 (Nsample, Ndata) 子矩阵逐样本做 lsqfit 非线性拟合
            _fit_result, _cov, _cond, _last_fit = fit(
                sub_sample, x_coor, model_ratio, model_fitpa, jack)
        # 统一由同一个协方差计算有效秩/样本秩，并用 fit_identifiability 组合门控条件
            effective_rank = covariance_effective_rank(_cov, fitpa.svdcut)
            sample_rank = covariance_sample_rank(_cov)
            gate_ok, gate_reason = fit_identifiability(
                Ndata, required_rank, effective_rank,
                sample_rank=sample_rank, has_prior=has_prior)
            fit_status, fit_reason, _ = fit_status_from_samples(
                _fit_result, _last_fit, has_prior=has_prior,
                failure_reason=None if gate_ok else gate_reason)
        for name in param_names + ["chi2"]:
            all_fit_result[name][:, _z] = _fit_result[name]
        all_cond[_z] = _cond
        fit_status_by_z[_z] = fit_status
        fit_reason_by_z[_z] = fit_reason
        effective_rank_by_z[_z] = effective_rank
        sample_rank_by_z[_z] = sample_rank

        if verbose:
            print(f"z={_z}")
            if fit_status in ("identifiable", "prior_constrained"):
                for name in param_names:
                    print(f"{name} = {all_fit_result[name][:, _z].mean():.3g} "
                          f"+- {sem(all_fit_result[name][:, _z], jack):.3g}")
                print(f"chi2 = {all_fit_result['chi2'][:, _z].mean():.3g}")
            else:
                print(f"fit status = {fit_status} "
                      f"({fit_reason})")
            print(f"fit z = {_z}, time: {time.perf_counter() - t0_fit:.2f}s\n")

        report_lines.append(f"z = {_z}")
        report_lines.append("-" * 72)
        report_lines.append(f"condition number = {_cond:.3g}")
        report_lines.append(
            f"fit status = {fit_status}")
        report_lines.append(
            f"effective covariance rank = {effective_rank}")
        report_lines.append(f"sample covariance rank = {sample_rank}")
        report_lines.append(f"required parameter rank = {required_rank}")
        if fit_status not in ("identifiable", "prior_constrained"):
            report_lines.append(f"fit skipped: {fit_reason}")
        report_lines.append("")
        if _last_fit is not None:
            report_lines.append(_last_fit.format(maxline=True))
        report_lines.append("")

    # ---- 汇总表 ----
    report_lines.append("=" * 72)
    report_lines.append("  Summary Table")
    report_lines.append("=" * 72)
    summary_rows = []
    for _z in range(sampa.Nx):
        row = [str(_z)]
        valid = (fit_status_by_z[_z] in ("identifiable", "prior_constrained")
                 and np.isfinite(all_fit_result["chi2"][:, _z]).all())
        if valid:
            for name in param_names:
                mean = all_fit_result[name][:, _z].mean()
                err = sem(all_fit_result[name][:, _z], jack)
                row.append(f"{mean:.3f}({err * 1e3:.0f})")
            row.append(f"{all_fit_result['chi2'][:, _z].mean():.2g}")
        else:
            row.extend(["N/A"] * (len(param_names) + 1))
        summary_rows.append(row)
    report_lines.append(make_summary_table(
        ["z"] + param_names + ["chi2/dof"], summary_rows))
    report_lines.append("")

    aggregate_status, aggregate_reason = aggregate_fit_statuses(
        fit_status_by_z, fit_reason_by_z)
    report_lines.insert(5, f"  fit status      : {aggregate_status}")
    report_lines.insert(6, f"  fit reason      : {aggregate_reason}")
    # 汇总逐 z 状态/秩元数据，与参数样本数组一起保存到 0_fit_data.npz
    fit_metadata = {
        "fit_status": aggregate_status,
        "fit_status_by_z": np.asarray(fit_status_by_z),
        "fit_reason": aggregate_reason,
        "fit_reason_by_z": np.asarray(fit_reason_by_z),
        "condition_number": all_cond,
        "effective_rank": effective_rank_by_z,
        "sample_rank": sample_rank_by_z,
        "required_rank": np.asarray(required_rank, dtype=np.int64),
    }
    all_fit_result.update(fit_metadata)
    # 写出 ASCII 报告（fit_dir 须已存在；run_ratio2pt 已创建）
    with open(os.path.join(fit_dir, "1_fit_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
    np.savez(
        os.path.join(fit_dir, "0_fit_data.npz"),
        **all_fit_result,
    )
    if verbose:
        print(f"report saved to {fit_dir}/1_fit_report.txt")
        print(f"fit result saved to {fit_dir}/0_fit_data.npz")
        print("==================== do_fit end ====================")
    return all_fit_result


def _fit_status_by_z(fit_result, nz):
    """解析拟合结果的逐 z 状态数组（内部辅助，供画图）。

    Parameters
    ----------
    fit_result : mapping
        含 ``fit_status_by_z``（新版）或 ``fit_status``（旧版/聚合）的拟合
        结果字典或 NPZ。
    nz : int
        期望的 z 列数（通常 ``para_c0.shape[1]``）。

    Returns
    -------
    np.ndarray, dtype "<U32", shape (nz,)
        逐 z 状态字符串：
        * ``fit_status_by_z`` 存在且展平后长度 == nz：原样 ``astype(str)``
          返回；
        * 存在但长度不符：全 ``"unavailable"``；
        * 不存在：若 ``fit_status`` 存在且为单元素，则广播成 nz 个同状态
          字符串；否则全 ``"unavailable"``。

    Raises
    ------
    本函数不显式抛异常；``np.asarray(...).reshape(-1)`` 对不可转换对象可能
    抛 ``TypeError``/``ValueError``（当前输入来自 ``.npz``/dict，正常为数组
    或字符串）。

    Notes
    -----
    与 ``_fh._status_by_z`` 的严格解析不同，本辅助会回退聚合状态并广播，
    以兼容旧版仅含 ``fit_status`` 的 NPZ 产物；旧产物缺乏显式状态时默认
    ``unavailable``，画图时会被当作无拟合可用。
    """
    status_by_z = fit_result.get("fit_status_by_z")
    if status_by_z is not None:
        status_by_z = np.asarray(status_by_z).reshape(-1)
        if status_by_z.size == nz:
            return status_by_z.astype(str)
        return np.full(nz, "unavailable", dtype="<U32")

    aggregate = fit_result.get("fit_status")
    if aggregate is None:
        return np.full(nz, "unavailable", dtype="<U32")
    aggregate = np.asarray(aggregate).reshape(-1)
    if aggregate.size != 1:
        return np.full(nz, "unavailable", dtype="<U32")
    return np.full(nz, str(aggregate[0]), dtype="<U32")


def _fit_reason_for_z(fit_result, z):
    """取得指定 z 的拟合状态原因字符串（内部辅助，供画图红字标注）。

    Parameters
    ----------
    fit_result : mapping
        拟合结果字典或 NPZ，可能含 ``fit_reason_by_z`` 与 ``fit_reason``。
    z : int
        要查询的 z 索引。

    Returns
    -------
    str
        优先返回 ``str(fit_reason_by_z[z])``（当数组存在、``z < size`` 且该
        元素字符串非空）；否则回退到单元素 ``fit_reason``；若 ``fit_reason``
        缺失、非单元素或数组访问失败，返回
        ``"central fit status is unavailable"``。

    Raises
    ------
    本函数不显式抛异常；异常路径通过 ``get``/空串判断返回默认文案。

    Notes
    -----
    用于 ``plot_ratio_fits`` 在无拟合面板底部标注
    ``fit unavailable: <reason>``；新旧 NPZ 均兼容。
    """
    reasons = fit_result.get("fit_reason_by_z")
    if reasons is not None:
        reasons = np.asarray(reasons).reshape(-1)
        if z < reasons.size and str(reasons[z]):
            return str(reasons[z])
    reason = fit_result.get("fit_reason")
    if reason is None:
        return "central fit status is unavailable"
    reason = np.asarray(reason).reshape(-1)
    if reason.size != 1:
        return "central fit status is unavailable"
    return str(reason[0])


def plot_ratio_fits(ratio, fit_result, sampa: SampleParams2pt,
                    fitpa: FitParams, plotpa: PlotParamsRatio,
                    out_dir: str, jack: bool, verbose=True) -> list:
    """绘制 02_ratio 结果图：``ratio.png``（逐 z 子图）、``c0.png``、``chi2.png``。

    Parameters
    ----------
    ratio : np.ndarray, shape (Nsample, dt, dtau, z)
        重采样 ratio 实数组；用于计算逐点均值和误差
        （``ratio.mean(0)``、``sem(ratio, jack)``）。
    fit_result : mapping
        拟合结果字典（``do_fit_and_report`` 返回或读回的 NPZ）；至少需
        ``c0``、``chi2`` 二维数组 ``(Nsample, Nx)`` 及状态字段，供状态
        兼容解析。
    sampa : SampleParams2pt
        提供 ``Nx``、``Pz``、``Px``、``Py``、``Nconf``、``Nsample``、
        ``conf_short``（部分用于标题，不参与路径）。
    fitpa : FitParams
        提供 ``dt_start``、``dt_end``、``nex`` 供图标题显示。
    plotpa : PlotParamsRatio
        提供 ``z_list``（面板）、``dt_list``（叠加曲线）、``xlim``、
        ``ylim``、``c0_ylim``、``colors``。
    out_dir : str
        输出目录（须已存在）；保存 ``ratio.png``、``c0.png``、``chi2.png``。
    jack : bool
        传给 ``sem`` 的 jackknife 开关（ratio 误差与 c0 误差）。
    verbose : bool, default True
        是否打印画图开始/保存路径/耗时日志。

    Returns
    -------
    list[str]
        三个保存路径的列表：
        ``[out_dir/ratio.png, out_dir/c0.png, out_dir/chi2.png]``，顺序固定。

    Raises
    ------
    KeyError
        ``fit_result`` 缺少 ``c0`` 或 ``chi2``。
    IndexError
        ``plotpa.z_list`` 含超出 ``para_c0.shape[1]``（Nx）的 z，或
        ``plotpa.dt_list``/``ratio`` 轴长与索引不匹配。
    ValueError / ZeroDivisionError
        ``plotpa.colors`` 为空（取模）或 matplotlib 长度不匹配等。
    OSError
        图片无法保存（目录缺失/不可写）。

    Notes
    -----
    1. 解析状态：``status_by_z = _fit_status_by_z(fit_result, Nx)``；
       ``fit_status_label`` 在全部 z 状态相同时取该状态，否则 ``"mixed"``。
    2. 有效 z 门控：
       ``valid_z = isin(status_by_z, ["identifiable",
       "prior_constrained"]) & isfinite(para_c0).all(0) &
       isfinite(chi2).all(0)``；仅对 ``valid_z`` 计算
       ``c0_mean = para_c0.mean(0)``、``c0_err = sem(para_c0, jack)``、
       ``chi2_mean = chi2.mean(0)``，其余位置为 NaN。
    3. ``ratio.png``：按 ``plotpa.z_list`` 在 3 列子图中画
       ``(tau-dt/2, ratio_mean[dt,tau,z]±ratio_err[dt,tau,z])``（颜色按
       ``plotpa.colors`` 循环）；有效 z 加灰色 c0±err 色带
       （横跨 ``plotpa.xlim``）与标题
       ``z=..., c0=mean(err*1e3取整), chi2=mean [status]``；无效 z 标题
       ``z=..., fit=status`` 并在底部红字 ``fit unavailable: <reason>``；
       所有面板 ``sharex=True, sharey=True``、``set_box_aspect(3/4)``，
       多余子图隐藏；统一 supxlabel/supylabel/suptitle。
    4. ``c0.png``：``plot_single_errbar(z_vals, c0_mean, c0_err, ...,
       xlim=[-0.5, Nx-0.5], ylim=plotpa.c0_ylim, title=...,
       label="c0")``；标题额外含 ``fit status = {fit_status_label}``。
    5. ``chi2.png``：``plot_single_chi2(z_vals, chi2_mean, ...,
       label="chi2/dof")``（使用该封装默认 ylim=(0,2) 与 y=1 参考线）。
    * 注意：无效 z 的 c0/chi2 为 NaN，但 ratio 子图仍画原始 ratio 曲线；
      本函数不校验 ``plotpa.z_list`` 非空/不越界，也不创建输出目录。
    """
    from ._plots import plot_single_chi2, plot_single_errbar
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if verbose:
        print("==================== plot_ratio start ====================")
    time0 = time.perf_counter()

    # 依次汇总 ratio 均值/误差、c0 与 chi2 数组；状态无效的 z 保持 NaN
    para_c0 = fit_result["c0"]
    chi2 = fit_result["chi2"]
    ratio_mean = ratio.mean(0)
    ratio_err = sem(ratio, jack)
    # 兼容旧 NPZ 的状态解析：优先逐 z 数组，缺失时回退聚合 fit_status
    status_by_z = _fit_status_by_z(fit_result, para_c0.shape[1])
    unique_status = np.unique(status_by_z)
    fit_status_label = (str(unique_status[0]) if unique_status.size == 1
                        else "mixed")
    status_valid = np.isin(status_by_z, ["identifiable", "prior_constrained"])
    # 有效 z 需同时满足：显式可辨识状态、c0 与 chi2 逐样本全有限
    valid_z = (status_valid
               & np.isfinite(para_c0).all(axis=0)
               & np.isfinite(chi2).all(axis=0))
    c0_mean = np.full(para_c0.shape[1], np.nan)
    c0_err = np.full(para_c0.shape[1], np.nan)
    chi2_mean = np.full(chi2.shape[1], np.nan)
    if np.any(valid_z):
        c0_mean[valid_z] = para_c0[:, valid_z].mean(0)
        c0_err[valid_z] = sem(para_c0[:, valid_z], jack)
        chi2_mean[valid_z] = chi2[:, valid_z].mean(0)

    # 以 3 列网格为 plotpa.z_list 的每个 z 创建面板（行数向上取整）
    n_z = len(plotpa.z_list)
    n_cols = 3
    n_rows = int(np.ceil(n_z / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.5, 4 * n_rows),
                             sharex=True, sharey=True, dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, _z in enumerate(plotpa.z_list):
        # 当前 z 的面板：逐 dt 叠加 ratio 误差棒（横坐标以 dt/2 居中）
        ax = axes_flat[idx]
        band_down = c0_mean[_z] - c0_err[_z]
        band_up = c0_mean[_z] + c0_err[_z]

        for i, dt in enumerate(plotpa.dt_list):
            tau_vals = np.arange(0, dt + 1)
            x_vals = tau_vals - dt / 2.0
            color = plotpa.colors[i % len(plotpa.colors)]
            ax.errorbar(x_vals, ratio_mean[dt, tau_vals, _z],
                        yerr=ratio_err[dt, tau_vals, _z],
                        fmt="x", color=color, ecolor=color, capsize=0,
                        markersize=7, markeredgewidth=1.8, linewidth=1.2,
                        zorder=3, label=f"dt={dt}")

        # 拟合 c0 色带横向覆盖 plotpa.xlim；仅有效 z 画色带与数值标题
        x_band = np.array(plotpa.xlim)
        # 有效 z 显示 c0±sem 色带；无效 z 保留原始 ratio 并在底部标注失败原因
        if valid_z[_z]:
            ax.fill_between(x_band, [band_down, band_down], [band_up, band_up],
                            color="gray", alpha=0.35, linewidth=0, zorder=1,
                            label="Fit c0")
            c0_str = (f"{para_c0[:, _z].mean():.3f}"
                      f"({sem(para_c0[:, _z], jack) * 1e3:.0f})")
            title = (f"z={_z}, c0={c0_str}, chi2={chi2_mean[_z]:.2f}"
                     f" [{status_by_z[_z]}]")
        else:
            title = f"z={_z}, fit={status_by_z[_z]}"
            ax.text(0.5, 0.08,
                    f"fit unavailable: {_fit_reason_for_z(fit_result, _z)}",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=8, color="darkred")
        ax.set_title(title, fontsize=12)
        ax.set_xlim(plotpa.xlim[0], plotpa.xlim[1])
        ax.set_ylim(plotpa.ylim[0], plotpa.ylim[1])
        ax.set_box_aspect(3 / 4)
        ax.legend(loc="upper right", fontsize=8)

    # 隐藏 3 列网格中多余的空子图，统一坐标轴标签与总标题
    for idx in range(n_z, n_rows * n_cols):
        axes_flat[idx].set_visible(False)

    fig.supxlabel("t_ins - t_sep/2", fontsize=16)
    fig.supylabel("C3 / C2", fontsize=16)
    fig.suptitle(
        f"Unpolarized, P({sampa.Px},{sampa.Py},{sampa.Pz}), "
        f"Nconf={sampa.Nconf}, Nsample = {sampa.Nsample}\n"
        f"fit: tsep = [{fitpa.dt_start}, {fitpa.dt_end}], nex = {fitpa.nex}",
        fontsize=13, y=1.02)
    plt.tight_layout()
    saved = [os.path.join(out_dir, "ratio.png")]
    fig.savefig(saved[0], bbox_inches="tight")
    plt.close(fig)

    # ---- c0 随 z 变化 ----
    z_vals = np.arange(sampa.Nx)
    title = (f"Unpolarized, P({sampa.Px},{sampa.Py},{sampa.Pz}), "
             f"Nconf={sampa.Nconf}, Nsample = {sampa.Nsample}\n"
             f"fit: tsep = [{fitpa.dt_start}, {fitpa.dt_end}], nex = {fitpa.nex}\n"
             f"fit status = {fit_status_label}")
    # ---- c0 vs z：均值±sem 误差棒（含 fit_status_label） ----
    saved.append(os.path.join(out_dir, "c0.png"))
    plot_single_errbar(z_vals, c0_mean, c0_err, saved[-1],
                       xlabel="z", ylabel="c0",
                       xlim=[-0.5, sampa.Nx - 0.5], ylim=plotpa.c0_ylim,
                       title=title, label="c0")

    # ---- chi2 随 z 变化 ----
    # ---- chi2/dof vs z：均值散点 + y=1 参考线 ----
    saved.append(os.path.join(out_dir, "chi2.png"))
    plot_single_chi2(z_vals, chi2_mean, saved[-1],
                     xlabel="z", title=title, label="chi2/dof")

    if verbose:
        print(f"plot saved to {out_dir}/ratio.png")
        print(f"plot saved to {out_dir}/c0.png")
        print(f"plot saved to {out_dir}/chi2.png")
        print(f"plot done, time: {time.perf_counter() - time0:.2f}s")
        print("==================== plot_ratio end ====================")
    return saved


def run_ratio2pt(data_root, out_root, sampa: SampleParams2pt,
                 fitpa_list, plotpa: PlotParamsRatio, jack: bool = True,
                 parts=(1, 3), verbose=True) -> dict:
    """02_ratio 全链入口：compute ratio → 多窗口拟合 → 画图（支持断点续跑）。

    Parameters
    ----------
    data_root : str
        输入数据根目录（2pt 切片与 OPE 文件布局见 ``load_raw``）。
    out_root : str
        输出根目录；本函数创建 ``<out_root>/<conf_short>/`` 与各拟合目录。
    sampa : SampleParams2pt
        系综/样本/动量参数。
    fitpa_list : list[FitParams]
        多个拟合窗口；每个窗口独立生成目录、拟合结果与图片。
    plotpa : PlotParamsRatio
        绘图参数，传给 ``plot_ratio_fits``。
    jack : bool, default True
        是否采用 jackknife 重采样/标准误语义（传给
        ``compute_ratio``/``do_fit_and_report``/``plot_ratio_fits``）。
    parts : tuple[int, int], default (1, 3)
        阶段控制，仅用 ``parts[0]``：``<=1`` 计算 ratio；``<=2`` 拟合；
        ``<=3`` 画图。
    verbose : bool, default True
        是否打印阶段进度、峰值内存、耗时与跳过信息。

    Returns
    -------
    dict
        * ``"ratio"``：``compute_ratio`` 返回或从文件读回的数组；
        * ``"saved"``：列表，累积各窗口 ``plot_ratio_fits`` 返回的图片路径
          （阶段 3 跳过时为空列表）；
        * ``"fit_results"``：仅当 ``fitpa_list`` 非空时存在，字典键为
          ``fit_dir_name(sampa, _fitpa)``（完整目录名），值为对应拟合结果
          字典（新拟合返回或 NPZ 读回）。

    Raises
    ------
    ValueError
        由 ``compute_ratio``/``do_fit_and_report`` 抛出的形状/参数/拟合
        门控异常。
    FileNotFoundError / OSError
        输入数据或跳过阶段所需既有
        ``ratio_*.npy`` / ``0_fit_data.npz`` 缺失，或输出不可写。

    Notes
    -----
    * 阶段 1：``ratio = compute_ratio(...)`` 后保存
      ``<ratio_dir>/<ratio_file_name(sampa)>``；verbose 打印
      ``_plots.get_peak_memory_gb()`` 峰值内存与耗时。跳过时
      ``np.load`` 既有文件。
    * 阶段 2：对每个 ``_fitpa`` 计算 ``_fit_dir =
      <ratio_dir>/<fit_dir_name(sampa, _fitpa)>``，``os.makedirs(...,
      exist_ok=True)``；``parts[0] <= 2`` 时调 ``do_fit_and_report``，否则
      读取 ``_fit_dir/0_fit_data.npz`` 并 ``dict(...)`` 转换。
    * 阶段 3：``parts[0] <= 3`` 时调 ``plot_ratio_fits`` 并把返回路径
      ``+=`` 到 ``result["saved"]``。
    * 断点续跑不校验已存在产物与当前配置是否一致；切换
      ``sampa``/``fitpa`` 后请清理旧目录或提升 ``parts[0]`` 重算。
    * 返回的 ``fit_results`` 键含 ``fit_`` 前缀；测试/读取端应使用
      ``fit_dir_name`` 生成相同键。
    """
    result = {"saved": []}
    # 输出目录：<out_root>/<conf_short>/ 下存 ratio、各窗口 fit_* 目录
    ratio_dir = os.path.join(out_root, sampa.conf_short)
    os.makedirs(ratio_dir, exist_ok=True)
    ratio_path = os.path.join(ratio_dir, ratio_file_name(sampa))

    if parts[0] <= 1:
        time0 = time.perf_counter()
        # 阶段 1：计算并保存 ratio；跳过时加载既有文件（不校验配置一致性）
        ratio = compute_ratio(data_root, sampa, jack, verbose=verbose)
        np.save(ratio_path, ratio)
        if verbose:
            from ._plots import get_peak_memory_gb
            print(f"ratio saved to {ratio_path}")
            print(f"Peak Memory: {get_peak_memory_gb():.3f} GB")
            print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
    else:
        ratio = np.load(ratio_path)
        if verbose:
            print(f"===== skip compute ratio, loading ratio from file =====")
            print(f"ratio loaded, shape: {ratio.shape}")

    result["ratio"] = ratio

    # 阶段 2/3：每个拟合窗口独立目录，按 parts[0] 决定重算还是读取
    for _fitpa in fitpa_list:
        _fit_dir = os.path.join(ratio_dir, fit_dir_name(sampa, _fitpa))
        os.makedirs(_fit_dir, exist_ok=True)
        if parts[0] <= 2:
            time0 = time.perf_counter()
            fit_result = do_fit_and_report(ratio, _fitpa, sampa, _fit_dir,
                                           jack, verbose=verbose)
            if verbose:
                print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
        else:
            if verbose:
                print(f"===== skip do_fit, loading from file =====")
            fit_result = dict(np.load(os.path.join(_fit_dir, "0_fit_data.npz")))
        # fit_results 键使用完整 fit_dir_name（含 tag 与 nex）
        result.setdefault("fit_results", {})[fit_dir_name(sampa, _fitpa)] = fit_result

        # 阶段 3：仅 parts[0]<=3 时重画图，否则跳过
        if parts[0] <= 3:
            result["saved"] += plot_ratio_fits(
                ratio, fit_result, sampa, _fitpa, plotpa, _fit_dir, jack,
                verbose=verbose)
    return result
