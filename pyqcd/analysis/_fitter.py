"""统计拟合工具（`pyqcd.analysis._fitter`）
==========================================

一、模块定位
------------
本模块是 ``pyqcd.analysis`` 的拟合与拟合诊断基础层，独立实现并功能对齐
参考脚本 ``refer/huangcl/98_tools/analysis_tools.py`` 的拟合部分：

* ``FitParams``：拟合参数配置（``p0``/``prior``/拟合窗/``svdcut``/``nex``/
  可选解析 Jacobian）；
* 协方差几何与可辨识性：``covariance_sample_rank``、
  ``covariance_effective_rank``、``fit_identifiability``；
* 卡方与自由度：``calc_chi2``、``calc_chi2_dof``；
* 逐样本 lsqfit 拟合封装 ``fit`` 与中心（全样本）拟合 ``fit_central``；
* 解析/数值模型 Jacobian 的局部秩评估（多尺度有限差分、驻点/折点/
  不可辨识分类；对应 ``_model_jacobian_rank`` 及一组下划线私有辅助）；
* ASCII 汇总表 ``make_summary_table`` 与报告头 ``fit_report_lines``
  （不引入 prettytable 依赖）。

统计基元 ``sem``/``cov_mat`` 复用 ``pyqcd.analysis._disconnected``；
``gvar``/``lsqfit`` 仅在 ``fit``/``fit_central`` 内延迟导入。模块自身不做
文件 IO，所有结果通过返回值交给上层工作流写盘/画图。

二、数学语义与数值约定
----------------------
* **协方差与相关矩阵本征系统**（``_correlation_eigensystem``）：输入必须
  为有限、方阵、Hermitian、对角非负的协方差 ``cov``（复数允许）。做法是先
  Hermitian 化 ``(C+C†)/2``，检查对称容差
  ``max|C|·max(n,1)·eps`` 与对角实/非负；仅保留对角 ``>0`` 的活跃分量
  （若零对角行/列存在非零元素则非 PSD 报错），将其归一化为相关矩阵
  ``corr = C_active/(std std^T)``，再 ``eigh`` 得到本征值（负值超过
  ``largest·n·eps`` 视非 PSD）与本征向量；``std = sqrt(diag_active)``。
  后续所有秩/卡方/白化都在此相关矩阵本征基下进行，数值尺度更稳。

* **SVD 调节语义**（``svdcut``，对齐 ``gvar/lsqfit``）：合法值为
  ``"auto"``（解析为常数 ``AUTO_SVDCUT = 1e-12``）、``None``、或有限标量
  ``|svdcut| < 1``（布尔/非标量/越界抛 ``ValueError``）：
  * ``None``：严格不调节；要求协方差严格正定，秩检查使用相关矩阵本征值
    ``> largest·n·eps``；白化保留这些非零模；
  * ``svdcut > 0``（包括 ``"auto"``）：**抬升**小于阈值的相关本征值
    ``max(λ_i, cutoff)``（``cutoff = svdcut·λ_max``），**不删除模**，
    有效秩等于活跃对角分量数；
  * ``svdcut < 0``：**删除**小模，仅保留
    ``λ_i >= |svdcut|·λ_max``（边界等号保留），有效秩为保留模数；
  * ``0.0``：在有效秩/白化中按 ``None`` 的样本秩阈值处理；在
    ``calc_chi2`` 中落入非负 ``svdcut`` 分支（``cutoff=0``，仍要求
    regulated 本征值全正）。
  正调节把零方差方向抬升为有限方差，以便继续拟合；负调节直接截断自由度。

* **可辨识性门**（``fit_identifiability``）：顺序检查
  1. ``n_data<=0`` 或 ``effective_rank<=0`` → 无数据自由度；
  2. ``sample_rank is not None and sample_rank<=0`` → 样本协方差无涨落模；
  3. ``has_prior`` → 返回 ``True`` 与 ``prior_constrained: data
     identifiability not established``（prior 约束可确定方向，但不宣称
     数据本身可辨识）；
  4. ``n_data<=n_params`` → Ndata 必须大于 Nparam；
  5. ``effective_rank<=n_params`` → 有效自由度必须大于 Nparam；
  6. ``sample_rank is not None and sample_rank<n_params`` → 样本秩不足。
  全部通过返回 ``(True, "identifiable")``。注意 prior 分支位于参数数/秩
  比较之前，因此 prior 存在且前两条通过时即使 ``n_data<=n_params`` 也允许
  拟合（与既有语义一致）。

* **卡方**（``calc_chi2`` / ``calc_chi2_dof``）：残差
  ``diff = y_data - y_fit`` 展平后，在相关矩阵本征基下
  ``t = V†(diff/std)``；正值/零 ``svdcut`` 用
  ``Σ |t_i|² / max(λ_i, cutoff)``，负 ``svdcut`` 仅对保留模
  ``Σ_{λ_i≥cutoff} |t_i|²/λ_i``；``svdcut=None`` 要求严格正定并直接
  解 ``diff† C⁻¹ diff``。``calc_chi2_dof`` 返回
  ``(chi2/dof, chi2, dof)``，其中 ``dof = covariance_effective_rank(cov,
  svdcut) - n_params``，``dof<=0`` 抛 ``ValueError``。

* **局部模型 Jacobian 秩**（``_model_jacobian_rank`` 等）：参数始终按实数
  扰动；若 ``FitParams.jacobian`` 为 ``None``，用多尺度中心/单边有限差分
  估计每列，并把模型输出转换到协方差白化度量
  ``M = R_reg^{-1/2} V† diag(1/std)`` 下的行空间；列各自归一化后，将实部
  与虚部上下堆叠做 SVD，阈值
  ``s_max·max(shape)·JACOBIAN_RANK_RTOL`` 统计秩。数值 Jacobian 会：
  1. 基步长 ``h0 = cbrt(eps)·max(1,|v|)``，在 ``2^-16..2^16`` 的 33 档步长
     阶梯上探测；
  2. 仅当相邻两档的单边（前向/后向）相对差均 ``<=1e-2`` 且中心差分相对
     变化 ``<=1e-3`` 时认为稳定，从全部稳定相邻对中取“最差相对误差最小”
     的较大步长中心差分；
  3. 若步长阶梯上范数按正幂 ``h^q, q>0`` 收敛（斜率均 ``>=0.5`` 且中位
     ``<=8``）判为驻点，返回零列；
  4. 若前若干档（最多前 4 个可用档）单边相对差全部 ``>1e-2`` 判为折点
     （不可微）并报错；
  5. 已有有限探测却无稳定差分 → 报“numerically indeterminate”；
  6. 连有限探测都没有 → 再用宽幅（``2^0,2^8,...,2^52`` 倍尺度）非导数
     探针区分“精确独立参数”与“被舍入吞掉的微小列”，两类都要求提供解析
     Jacobian，错误信息不同；
  7. 解析 Jacobian 可为 ``{参数名: (Ndata,)}``（键集合须等于参数名集合）
     或 ``(Ndata,Nparam)``（列顺序同 ``param_names``），形状/有限性严格校验。

* **逐样本拟合**（``fit``）：输入 ``y_coor`` 必须二维实有限
  ``(Nsample,Ndata)``；协方差只由全部样本通过 ``cov_mat(y_coor,
  jackknife=jackknife)`` 计算一次（不随 debug 截断而改变）。先做
  ``fit_identifiability`` 门，未通过直接返回全 NaN 结果与 ``None``
  last_fit；``svdcut=None`` 且样本秩不足抛 ``ValueError``。随后对前
  ``Nfit`` 个样本（debug 时 ``min(debugNfit,Nsample)``）逐个调用
  ``lsqfit.nonlinear_fit``（prior 非空优先 prior，否则 p0；``svdcut`` 传解析
  后的值），校验参数有限标量、模型重算有限、残差有限；无 prior 时再对
  拟合点处的模型 Jacobian 做度量白化秩检查，秩 ``< n_params`` 的样本结果
  保持 NaN 且不写入；成功样本在其 lsqfit 对象上附
  ``pyqcd_fit_status``（``identifiable``/``prior_constrained``）与
  ``pyqcd_data_identifiable``，记录参数均值与 ``chi2/dof``；返回
  ``(fit_result, cov, cond, last_fit_info)``，其中 ``fit_result`` 含参数键与
  保留键 ``"chi2"``（值为 lsqfit 的 ``chi2/dof``）。

* **中心拟合**（``fit_central``）：用**原始全样本** ``y`` 与给定协方差
  ``cov`` 做一次完整拟合，返回 ``(fit_info, status, reason, metadata)``；
  与逐样本复制品拟合互补而非替代。先做总可辨识性门（失败返回
  ``(None, "statistically_unidentifiable", gate_reason, metadata)``），
  ``svdcut=None`` 且奇异抛 ``ValueError``；lsqfit 后校验参数/残差并记录
  ``residual_rms``；无 prior 时再做中心点模型 Jacobian 秩检查（失败返回
  ``(None, "statistically_unidentifiable", "central model Jacobian ...",
  metadata)``）；成功时状态为 ``identifiable`` 或 ``prior_constrained``，
  reason 恒为 ``"identifiable"``。``jackknife`` 只写入 metadata 供记录，
  不重新计算协方差。

* **报告/表格**：``make_summary_table`` 生成纯 ASCII 网格（表头居中、
  单元格默认居中，可用 ``align`` 指定 ``l``/``r``；无外部依赖）；
  ``fit_report_lines`` 生成两行分隔线 + 标题 + ``键(14 宽): 值`` + 分隔线 +
  空行。上层模块在这些基础行上追加逐 z 明细与汇总表。

三、公开 API 一览
-----------------
* ``FitParams``：拟合配置 dataclass；常量 ``AUTO_SVDCUT=1e-12`` 与
  ``JACOBIAN_*`` 数值阈值。
* ``covariance_sample_rank(cov)``：原始样本秩（相关矩阵尺度阈值）。
* ``covariance_effective_rank(cov, svdcut=None)``：svdcut 调节后的有效秩。
* ``fit_identifiability(n_data, n_params, effective_rank,
  sample_rank=None, has_prior=False)``：统一可辨识门。
* ``calc_chi2(y_data, y_fit, cov, svdcut=None)``：Hermitian/SVD 卡方。
* ``calc_chi2_dof(y_data, y_fit, cov, n_params, svdcut=None)``：返回
  ``(chi2/dof, chi2, dof)``。
* ``fit(y_coor, x_coor, model, fitpa, jackknife=False, debug=False,
  debugNfit=20)``：逐样本拟合。
* ``fit_central(y_coor, x_coor, model, fitpa, cov, jackknife=False)``：
  全样本单次中心拟合与状态/元数据。
* ``make_summary_table(field_names, rows, align=None)``：ASCII 表格。
* ``fit_report_lines(title, header, sep="="*72)``：报告头行列表。
* 私有辅助：``_correlation_eigensystem``、``_validate_svdcut``、
  ``_JacobianMetric``、``_covariance_sample_rank_from_eigensystem``、
  ``_covariance_effective_rank_from_eigensystem``、
  ``_prepare_jacobian_metric``、``_require_finite_array``、
  ``_evaluate_finite_model``、``_whiten_model_jacobian``、
  ``_relative_column_change``、``_FiniteDifferenceProbe``、
  ``_real_parameter_scalar``、``_finite_difference_probe``、
  ``_probe_scale_norm``、``_looks_like_stationary_point``、
  ``_has_far_parameter_response``（含内嵌 ``dependency_output``）、
  ``_finite_difference_column``、``_jacobian_matrix_rank``、
  ``_numerical_model_jacobian_rank``、``_model_jacobian_rank``。

四、数据流与上下游
------------------
* **上游**：模型可调用对象 ``model(x_coor, parameters) -> (Ndata,)``；数据
  数组与协方差来自上层 ``_disconnected.cov_mat``/重采样样本。
* **下游**：``_ratio2pt``、``_bare_matrix``、``_proton_energy``、``_fh`` 等
  工作流调用 ``FitParams``/``fit``/``fit_central``/``fit_report_lines``/
  ``make_summary_table``；``_disconnected.fit_status_from_samples`` 读取
  ``fit``/``fit_central`` 写入 lsqfit 对象的 ``pyqcd_fit_status`` 与
  ``pyqcd_data_identifiable`` 属性；``pyqcd.testing`` 的契约测试直接断言
  秩/门控/数值 Jacobian 行为。

五、最小使用示例
----------------
.. code-block:: python

    import numpy as np
    from pyqcd.analysis import FitParams, fit, fit_central, calc_chi2

    def model(x, p):
        x = np.asarray(x, dtype=float)
        return p["a"] * np.exp(-p["m"] * x)

    y = np.stack([model(np.arange(6), {"a": 1.0, "m": 0.5}) for _ in range(8)])
    fitpa = FitParams(p0={"a": 1.0, "m": 0.5}, svdcut="auto")
    result, cov, cond, last = fit(y, np.arange(6), model, fitpa)
    # 中心拟合（给定完整协方差）：
    info, status, reason, meta = fit_central(
        y.mean(0), np.arange(6), model, fitpa, cov)
    print(result["a"].mean(), calc_chi2(y[0], model(np.arange(6),
          {"a": 1.0, "m": 0.5}), cov))

六、注意事项、边界与兼容约定
----------------------------
1. **``svdcut`` 严格校验**：字符串只接受 ``"auto"``；标量必须有限且
   ``abs(svdcut) < 1``；布尔值（``bool``/``np.bool_``）被拒绝；非标量数组
   被拒绝。``"auto"`` 在进入 lsqfit/白化前解析为 ``1e-12``。
2. **协方差要求**：方阵、有限、Hermitian（容差内）、对角非负、半正定；
   零对角分量必须整行整列严格为零才不会破坏 PSD 校验；``calc_chi2`` 在
   非 ``None`` 的 ``svdcut`` 下额外要求 ``active`` 全真（对角全正）。
3. **复数支持边界**：协方差/模型输出/Jacobian 可为复数，参数始终按实标量
   校验（有非零虚部报 ``ValueError``）；但 ``fit`` 与 ``fit_central`` 的
   观测 ``y_coor`` 必须为实（复数需显式堆叠实/虚分量并配匹配协方差）。
   ``calc_chi2`` 允许复数 ``diff``，结果须为实（微小虚部由
   ``real_if_close`` 吸收，否则报 ``ValueError``）。
4. **模型输出契约**：任何 ``_evaluate_finite_model`` 调用都要求模型返回
   恰好一维 ``(Ndata,)`` 的有限数值数组；标量/多维/NaN/Inf 均抛
   ``ValueError``。数值 Jacobian 的宽幅 ``dependency_output`` 对非有限值
   返回 None（而非报错），但形状/类型错误仍传播。
5. **数值 Jacobian 的语义边界**：多尺度探测通过相对变化判稳，不能证明
   严格解析零列；精确独立参数在本地阶梯无响应，宽幅探针若无响应仍报
   “no finite black-box probe can prove an exactly zero local column”，
   此时应显式提供解析 ``jacobian``。折点判定要求至少 3 个有限探针且前
   最多 4 档均单边不一致；驻点要求至少 3 个探针且斜率全 ``>=0.5``、中位
   ``<=8``。解析 Jacobian 的映射键须与 ``param_names`` 完全相同，矩阵列
   顺序须按 ``p0`` 键顺序。
6. **``fit`` 返回值与跳过样本**：``fit_result`` 数组长度恒为全部
   ``Nsample``；可辨识性门失败直接返回全 NaN、``cov,cond,None``；
   ``svdcut=None`` 且样本秩``<Ndata`` 抛 ``ValueError``；逐样本 Jacobian
   秩不足的样本保留 NaN 且不更新 ``last_fit_info``；全部样本失败时
   ``last_fit_info=None``。debug 模式只拟合前 Nfit 个，其余保持 NaN。
   ``y_coor`` 为二维要求严格；``fit_result`` 的 ``"chi2"`` 为保留键，参数名
   不应与之冲突。
7. **``fit_central`` 返回细节**：失败路径的 metadata 不完整（总门失败仅有
   ``n_data/n_param/effective_rank/sample_rank/svdcut/jackknife_covariance``；
   模型秩失败时额外含 ``residual_rms/model_rank``，但不含
   ``parameter/chi2/dof/chi2_dof``）；成功路径才含这些字段。成功时第三个
   返回值恒为字面量 ``"identifiable"``（即使 status 为
   ``prior_constrained``）；调用方应以 ``status`` 判断可辨识性。
   ``jackknife`` 仅记录在 ``metadata["jackknife_covariance"]``。
8. **表格/报告格式**：``make_summary_table`` 要求每行长度至少等于列数
   （首轮计算列宽会索引 ``r[i]``），超出列数的单元格被 ``zip`` 忽略；
   ``align`` 中未知取值一律按居中；返回字符串不含末尾换行。报告头
   ``fit_report_lines`` 返回行列表（含末尾空行），header 的插入顺序决定
   输出顺序，键宽度格式 ``f"  {k:14s}: {v}"``。
9. **性能/内存**：协方差本征分解在每次 ``fit`` 调用只做一次并复用为
   ``_JacobianMetric``；逐样本循环中模型 Jacobian 与 lsqfit 分开求值，
   数值 Jacobian 每列每档都会调用模型两次（每列最多 33 档），对大
   ``Ndata``/高维参数较昂贵，生产可提供解析 ``jacobian``。
10. **保留键/状态属性**：``fit``/``fit_central`` 强制附加
    ``pyqcd_fit_status`` 与 ``pyqcd_data_identifiable`` 到 lsqfit 对象，
    不改变既有四元返回解包；下游 ``fit_status_from_samples`` 依赖该约定。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ._disconnected import sem, cov_mat


# SVD 调节默认尺度（FitParams.svdcut="auto" 解析值）
AUTO_SVDCUT = 1.0e-12
# 数值 Jacobian 多尺度探测阈值：基步长 ~ cbrt(eps)、单边一致 1e-2、中心稳定 1e-3、秩容差 sqrt(eps)
JACOBIAN_RELATIVE_STEP = np.cbrt(np.finfo(np.float64).eps)
JACOBIAN_STABILITY_RTOL = 1.0e-3
JACOBIAN_RANK_RTOL = np.sqrt(np.finfo(np.float64).eps)
JACOBIAN_SIDE_RTOL = 1.0e-2
JACOBIAN_LOCAL_MIN_EXPONENT = -16
JACOBIAN_LOCAL_MAX_EXPONENT = 16
# 局部步长阶梯指数范围 -16..16；宽幅诊断探针指数取到 2^52
JACOBIAN_DIAGNOSTIC_EXPONENT = 52


@dataclass
class FitParams:
    """拟合配置 dataclass（传给 ``fit`` / ``fit_central`` / 各工作流拟合助手）。

    Attributes
    ----------
    p0 : dict
        参数名到初值的映射；键顺序决定 ``fit_result`` 与解析 Jacobian 的
        参数顺序；``model(x, parameters)`` 会以该字典（或优化器参数）调用。
        不能为空? 空字典时 n_params=0，fit 会按无参数模型进行（一般由上层
        保证至少一个参数）。
    prior : dict | None, default None
        参数先验映射；非空时 ``set(prior.keys())`` 必须与 ``p0.keys()``
        完全一致，``fit`` 使用 ``lsqfit.nonlinear_fit(..., prior=...)`` 而
        不传 ``p0``，状态为 ``prior_constrained`` 且跳过模型 Jacobian 秩门。
    dt_start : int, default 0
        拟合窗口起始时间/坐标标签；本模块不使用，供上层工作流构造 x_coor
        与报告使用。
    dt_end : int, default 10
        拟合窗口结束时间/坐标标签（含端点由上层决定）。
    svdcut : float | str | None, default "auto"
        SVD 调节参数：``"auto"`` → ``1e-12``；``None`` 不调节；正标量抬升小
        相关本征值；负标量截断小模。要求有限且 ``|svdcut|<1``（布尔/非标量
        拒绝）。
    nex : int, default 0
        FH/比值等沿 τ 方向两端各去掉的点数；本模块不解释，仅随 FitParams
        传给上层用于坐标与命名。
    jacobian : callable | None, default None
        可选解析实参数 Jacobian：``jacobian(x, p)`` 返回
        ``{参数名: (Ndata,)}``（键集合须等于 ``p0`` 键集合）或
        ``(Ndata, Nparam)``（列顺序同 ``p0``）。``None`` 时模型秩门使用
        多尺度数值差分（可能对不可微/黑盒零列报错）。

    Notes
    -----
    1. ``svdcut`` 的合法性不在构造时检查，而是在 ``fit``/``calc_chi2`` 等
       处经 ``_validate_svdcut`` 校验。
    2. ``prior`` 非空时仍会先以 ``p0`` 评估模型/输出形状（``fit`` 开头调用
       ``_evaluate_finite_model``），因此 ``p0`` 需要有可用初值。
    """

    p0: dict
    prior: dict = None
    dt_start: int = 0
    dt_end: int = 10
    svdcut: Union[float, str, None] = "auto"
    nex: int = 0   # FH 等 τ 方向两端各去掉的点数
    jacobian: Optional[Callable] = None
    # 可选：精确的实参数 Jacobian，调用形式 jacobian(x, p) ->
    # {参数名: (Ndata,)} 或按 p0 键顺序排列的 (Ndata, Nparam) 矩阵。


def _correlation_eigensystem(cov: np.ndarray):
    """校验 Hermitian 协方差并计算其“活跃分量相关矩阵”的本征系统。

    Parameters
    ----------
    cov : np.ndarray, shape (n, n)
        协方差矩阵（可为复数）；要求二维方阵、有限、Hermitian、对角非负、
        PSD。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(hermitian, active, eigval, eigvec, std)``：
        * ``hermitian``：``(C+C†)/2`` 提升到至少 float64/complex128 的矩阵；
        * ``active``：长度 n 的布尔数组，对角 ``>0`` 的分量；
        * ``eigval``：活跃分量相关矩阵的本征值（升序、非负，负值被 clamp
          到 0；无活跃分量为空数组）；
        * ``eigvec``：对应正交本征向量（形状 ``(#active,#active)``；无活跃
          分量时为 ``(0,0)``）；
        * ``std``：活跃对角元的平方根（长度 ``#active``）。

    Raises
    ------
    ValueError
        下列任一条件触发（消息分别为）：
        * 非二维方阵：``cov must be a square matrix``；
        * 含非有限值：``cov must contain only finite values``；
        * 非 Hermitian：``cov must be Hermitian``（容差
          ``max|C|·max(n,1)·eps``）；
        * 对角含非零虚部：``cov diagonal must be real``；
        * 对角为负：``cov diagonal must be non-negative``；
        * 零对角分量的行/列有非零元素：``cov must be positive semidefinite``；
        * 相关矩阵最小本征值低于 ``-largest·n·eps``：``cov must be positive
          semidefinite``。

    Notes
    -----
    1. 检查顺序：先做 shape/有限性 → dtype 提升 → Hermitian 化与对称容差
       → 对角实数/非负 → 活跃掩码与零行列检查 → 相关矩阵归一化 → eigh →
       本征值负容差检查并 clamp 到 0。
    2. 仅激活对角严格为正的分量；若某对角为 0，则对应行和列必须全 0
       （使用原始 ``matrix`` 判断），否则认为非 PSD。
    3. 相关矩阵去除量纲，提升病态协方差的数值稳定性；所有后续
       chi2/svdcut/白化都基于该本征系统。
    4. 全零协方差返回活跃掩码全 False、空本征系统与空 ``std``。
    """
    matrix = np.asarray(cov)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cov must be a square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("cov must contain only finite values")
    # 提升到至少 float64/complex128，避免低精度矩阵在容差判断中失真
    matrix = np.asarray(matrix, dtype=np.result_type(matrix.dtype, np.float64))
    # 先 Hermitian 化；对称容差按矩阵尺度*维度*eps 判断，允许复数协方差
    hermitian = (matrix + matrix.conj().T) * 0.5
    scale_matrix = float(np.max(np.abs(matrix), initial=0.0))
    symmetry_tolerance = (
        scale_matrix * max(matrix.shape[0], 1) * np.finfo(np.float64).eps
    )
    if np.max(np.abs(matrix - matrix.conj().T), initial=0.0) > symmetry_tolerance:
        raise ValueError("cov must be Hermitian")

    # 对角必须为实数且非负；零对角分量必须整行整列为 0（否则非 PSD）
    diagonal = np.real_if_close(np.diag(hermitian))
    if np.iscomplexobj(diagonal):
        raise ValueError("cov diagonal must be real")
    diagonal = np.asarray(diagonal, dtype=np.float64)
    if np.any(diagonal < 0.0):
        raise ValueError("cov diagonal must be non-negative")
    # 仅保留方差为正的活跃分量；零方差分量在相关矩阵中排除
    active = diagonal > 0.0
    inactive = ~active
    if np.any(inactive) and (
            np.any(matrix[inactive, :] != 0.0)
            or np.any(matrix[:, inactive] != 0.0)):
        raise ValueError("cov must be positive semidefinite")
    if not np.any(active):
        return hermitian, active, np.empty(0), np.empty((0, 0)), np.empty(0)

    # 在活跃分量上归一化为相关矩阵（对角=1），尺度统一后做 eigh
    std = np.sqrt(diagonal[active])
    corr = hermitian[np.ix_(active, active)] / std[:, None] / std[None, :]
    corr = (corr + corr.conj().T) * 0.5
    # 相关矩阵本征分解：负本征值超出 roundoff 容差视为非 PSD；否则 clamp 到 0
    eigval, eigvec = np.linalg.eigh(corr)
    largest = max(float(eigval[-1]), 0.0)
    tolerance = largest * corr.shape[0] * np.finfo(np.float64).eps
    if eigval[0] < -tolerance:
        raise ValueError("cov must be positive semidefinite")
    eigval = np.maximum(eigval, 0.0)
    return hermitian, active, eigval, eigvec, std


def _validate_svdcut(
    svdcut: Union[float, str, None],
) -> Optional[float]:
    """校验并规范化 ``svdcut`` 参数。

    Parameters
    ----------
    svdcut : float | str | None
        待校验的 SVD 调节参数。

    Returns
    -------
    float | None
        * ``None`` → ``None``；
        * 字符串 ``"auto"`` → ``AUTO_SVDCUT``（``1.0e-12``）；
        * 数值 → ``float(svdcut)``（可正/负/零，要求 ``|svdcut| < 1``）。

    Raises
    ------
    ValueError
        * 字符串不是 ``"auto"``：``svdcut string value must be 'auto'``；
        * 布尔值/非标量/非有限/``abs>=1``：
          ``svdcut must be a finite scalar with abs(svdcut) < 1``。

    Notes
    -----
    * 用 ``np.isscalar`` 拒绝 numpy 数组；``bool``/``np.bool_`` 被显式拒绝
      （避免 True/False 被当 1/0 使用）。
    * 该函数不判断正负语义，语义由调用方（``calc_chi2``/秩/白化）区分：
      正抬升、负删除、0 特殊。
    * ``np.isfinite(svdcut)`` 对复数标量返回 bool，而 ``float(complex)``
      可能抛 ``TypeError``；调用方通常传实标量。
    """
    if svdcut is None:
        return None
    # 字符串只接受 "auto"，解析为 AUTO_SVDCUT=1e-12；None 原样返回
    if isinstance(svdcut, str):
        if svdcut == "auto":
            return AUTO_SVDCUT
        raise ValueError("svdcut string value must be 'auto'")
    # 拒绝布尔、非标量、非有限及 |svdcut|>=1 的值（避免误当 0/1 使用）
    if (isinstance(svdcut, (bool, np.bool_))
            or not np.isscalar(svdcut)
            or not np.isfinite(svdcut)
            or abs(float(svdcut)) >= 1.0):
        raise ValueError("svdcut must be a finite scalar with abs(svdcut) < 1")
    return float(svdcut)


@dataclass(frozen=True)
class _JacobianMetric:
    """不可变的协方差白化度量（frozen dataclass），供各样本 Jacobian 秩检查复用。

    Attributes
    ----------
    matrix : np.ndarray, shape (n, n)
        Hermitian 化后的完整协方差。
    active : np.ndarray, dtype bool, shape (n,)
        对角 >0 的活跃分量掩码。
    eigval : np.ndarray
        活跃相关矩阵本征值（已 clamp 非负）。
    eigvec : np.ndarray, shape (#active, #active)
        对应相关矩阵正交本征向量（列为本征矢）。
    std : np.ndarray, shape (#active,)
        活跃分量对角标准差 ``sqrt(diag)``。
    retained : np.ndarray, dtype bool, shape (#active,)
        在给定 svdcut 下保留的模态掩码。
    denominators : np.ndarray
        与 ``retained`` 对应的白化方差：``None/0`` 时为本征值、负 cut 时为
        保留的 ``eigval``、正 cut 时为 ``max(eigval, cutoff)``；任何元素
        ``<=0`` 在构造前会抛 ``LinAlgError``。

    Notes
    -----
    frozen 防止在样本循环中被误改；``_prepare_jacobian_metric`` 一次构造后
    传给 ``_whiten_model_jacobian``/``_jacobian_matrix_rank`` 供所有样本
    共享，避免重复 eigh。
    """

    matrix: np.ndarray
    active: np.ndarray
    eigval: np.ndarray
    eigvec: np.ndarray
    std: np.ndarray
    retained: np.ndarray
    denominators: np.ndarray


def _covariance_sample_rank_from_eigensystem(eigensystem) -> int:
    """从已计算的本征系统返回样本协方差信息秩（不重复分解）。

    Parameters
    ----------
    eigensystem : tuple
        ``_correlation_eigensystem`` 返回的五元组
        ``(matrix, active, eigval, eigvec, std)``。

    Returns
    -------
    int
        若没有活跃分量返回 0；否则返回满足
        ``eigval > max(eigval[-1], 0)·eigval.size·eps`` 的模态数。

    Notes
    -----
    阈值严格大于；最大本征值为 0 时容差为 0，计数为 0。该秩是“未做
    svdcut 调节”的样本信息秩，也是 ``svdcut=None/0`` 下的有效秩。
    """
    _, active, eigval, _, _ = eigensystem
    if not np.any(active):
        return 0
    largest = max(float(eigval[-1]), 0.0)
    tolerance = largest * eigval.size * np.finfo(np.float64).eps
    return int(np.count_nonzero(eigval > tolerance))


def _covariance_effective_rank_from_eigensystem(
    eigensystem,
    svdcut: Union[float, str, None],
) -> int:
    """从已计算的本征系统与 ``svdcut`` 返回调节后的有效秩。

    Parameters
    ----------
    eigensystem : tuple
        ``_correlation_eigensystem`` 返回的五元组。
    svdcut : float | str | None
        调节参数，语义见模块文档；内部经 ``_validate_svdcut`` 校验/解析。

    Returns
    -------
    int
        * 若协方差维数为 0 或没有活跃分量 → 0（注意先检查
          ``matrix.shape[0]==0 or not np.any(active)``，全零对角但 n>0 也
          返回 0）；
        * ``svdcut is None`` → 样本秩（``eigval > 容差`` 计数）；
        * 解析后 ``svdcut==0`` → 样本秩（与 None 相同）；
        * 解析后 ``svdcut>0`` → 活跃分量总数 ``count_nonzero(active)``
          （正 cut 抬升小模、不删模）；
        * 解析后 ``svdcut<0`` → 满足
          ``eigval >= abs(svdcut)·max(eigval[-1],0)`` 的模态数（等号保留）。

    Raises
    ------
    ValueError
        ``svdcut`` 字符串/数值非法（来自 ``_validate_svdcut``）。

    Notes
    -----
    正 ``svdcut`` 具有“把零/小方差方向抬升为可辨识数据自由度”的 gvar 语义，
    因此有效秩可等于活跃对角分量数（可能大于原始数值秩）；负 ``svdcut``
    等价于截断小模，故有效秩不超过样本秩。
    """
    matrix, active, eigval, _, _ = eigensystem
    if matrix.shape[0] == 0 or not np.any(active):
        return 0
    if svdcut is None:
        return _covariance_sample_rank_from_eigensystem(eigensystem)
    resolved_svdcut = _validate_svdcut(svdcut)
    # svdcut=None 或 0：使用样本秩阈值（相关本征值 > largest*n*eps）
    if resolved_svdcut == 0.0:
        return _covariance_sample_rank_from_eigensystem(eigensystem)
    # 正 svdcut（gvar/lsqfit）：抬升小相关本征值而非删除，有效秩=活跃分量数
    if resolved_svdcut > 0.0:
        # gvar/lsqfit 对正 svdcut 的语义：抬升小的相关本征值（不删除模）
        return int(np.count_nonzero(active))
    # 负 svdcut：仅保留 eigenvalue >= |cut|*largest 的模态（边界等号保留）
    cutoff = abs(resolved_svdcut) * max(float(eigval[-1]), 0.0)
    # gvar 对负 svdcut 边界上的本征值按 >= 保留（等号包含）
    return int(np.count_nonzero(eigval >= cutoff))


def _prepare_jacobian_metric(
    eigensystem,
    svdcut: Union[float, str, None],
) -> _JacobianMetric:
    """根据本征系统与 ``svdcut`` 预计算 Jacobian 白化度量。

    Parameters
    ----------
    eigensystem : tuple
        ``_correlation_eigensystem`` 返回的五元组。
    svdcut : float | str | None
        SVD 调节参数（经 ``_validate_svdcut``）。

    Returns
    -------
    _JacobianMetric
        含 ``matrix/active/eigval/eigvec/std/retained/denominators``。

    Raises
    ------
    ValueError
        ``svdcut`` 非法。
    np.linalg.LinAlgError
        若选定 ``denominators`` 中存在 ``<=0``（如负 cut 截掉全部模、正
        cut 且最大本征值为 0、或相关矩阵奇异却按 None/0 保留）时抛出
        ``"regulated covariance is singular while whitening model Jacobian"``。

    Notes
    -----
    分支：
    * 无活跃模态（``eigval.size==0``）：``retained`` 空 bool、分母空；
    * ``svdcut`` 为 ``None`` 或解析为 0：保留 ``eigval > largest·n·eps``，
      分母为该模态本征值；
    * 正值：全部保留（``retained=ones``），分母为
      ``max(eigval, svdcut·largest)``；
    * 负值：保留 ``eigval >= abs(svdcut)·largest``，分母为本征值。
    白化时未保留模态被丢弃，分母 ``sqrt`` 即各保留模态的度量标准差。
    """
    matrix, active, eigval, eigvec, std = eigensystem
    resolved_svdcut = _validate_svdcut(svdcut)
    if eigval.size == 0:
        retained = np.empty(0, dtype=bool)
        denominators = np.empty(0, dtype=np.float64)
    # None/0：保留超过 roundoff 阈值（largest*n*eps）的模态，分母取原本征值
    elif resolved_svdcut is None or resolved_svdcut == 0.0:
        largest = max(float(eigval[-1]), 0.0)
        tolerance = largest * eigval.size * np.finfo(np.float64).eps
        retained = eigval > tolerance
        denominators = eigval[retained]
    # 正 cut：保留全部模态（retained 全真），方差下限为 max(eigval, cutoff)
    elif resolved_svdcut > 0.0:
        largest = max(float(eigval[-1]), 0.0)
        cutoff = resolved_svdcut * largest
        retained = np.ones(eigval.shape, dtype=bool)
        denominators = np.maximum(eigval, cutoff)
    else:
        largest = max(float(eigval[-1]), 0.0)
        # 负 cut：只保留 λ>=|cut|*largest 的模态，分母为保留的本征值
        cutoff = abs(resolved_svdcut) * largest
        retained = eigval >= cutoff
        denominators = eigval[retained]

    # 白化要求所有保留模的方差严格为正，否则矩阵不可逆
    if np.any(denominators <= 0.0):
        raise np.linalg.LinAlgError(
            "regulated covariance is singular while whitening model Jacobian"
        )
    return _JacobianMetric(
        matrix=matrix,
        active=active,
        eigval=eigval,
        eigvec=eigvec,
        std=std,
        retained=retained,
        denominators=denominators,
    )


def covariance_effective_rank(
    cov: np.ndarray,
    svdcut: Union[float, str, None] = None,
) -> int:
    """返回与当前 ``gvar/lsqfit`` SVD 语义一致的数据自由度（有效秩）。

    Parameters
    ----------
    cov : np.ndarray, shape (n, n)
        协方差矩阵（Hermitian、有限、PSD）。
    svdcut : float | str | None, default None
        调节参数；注意本函数默认 ``None``（严格/样本秩），不同于
        ``FitParams.svdcut`` 默认 ``"auto"``。``"auto"`` 解析为 ``1e-12``。

    Returns
    -------
    int
        调节后的有效秩，见
        ``_covariance_effective_rank_from_eigensystem``。

    Raises
    ------
    ValueError
        协方差非法或 ``svdcut`` 非法。

    Notes
    -----
    正 ``svdcut`` 抬升小本征值不删除模态，返回活跃对角分量数；负 ``svdcut``
    删除小模态；``None`` 返回满足阈值 ``eigval > largest·n·eps`` 的原始
    样本秩。该函数每次调用都会重新计算协方差本征分解；批量场景可在内部
    复用已算 eigensystem 的私有函数。
    """
    eigensystem = _correlation_eigensystem(cov)
    # 复用同一次 eigensystem 计算调节后有效秩（默认 svdcut=None 即样本秩）
    return _covariance_effective_rank_from_eigensystem(eigensystem, svdcut)


def covariance_sample_rank(cov: np.ndarray) -> int:
    """返回 SVD 调节前、按相关矩阵尺度计算的样本协方差信息秩。

    Parameters
    ----------
    cov : np.ndarray, shape (n, n)
        协方差矩阵。

    Returns
    -------
    int
        活跃分量相关矩阵中满足
        ``eigval > max(eigval[-1],0)·count·eps`` 的本征值个数；
        零/无活跃分量为 0。

    Raises
    ------
    ValueError
        协方差矩阵非法（shape/有限/Hermitian/对角/PSD 检查失败）。

    Notes
    -----
    与 ``covariance_effective_rank(cov, None)`` 结果相同；用于诊断实际样本
    涨落自由度，尤其当使用正 ``svdcut`` 抬升后有效秩会大于样本秩。
    """
    eigensystem = _correlation_eigensystem(cov)
    return _covariance_sample_rank_from_eigensystem(eigensystem)


def fit_identifiability(
    n_data: int,
    n_params: int,
    effective_rank: int,
    sample_rank: Optional[int] = None,
    has_prior: bool = False,
) -> Tuple[bool, str]:
    """统一判断相关拟合是否可执行，返回可辨识性状态说明。

    Parameters
    ----------
    n_data : int
        观测数据点数（例如 ``Ndata``）。
    n_params : int
        拟合参数个数。
    effective_rank : int
        经 ``svdcut`` 调节后的数据自由度/有效秩。
    sample_rank : int | None, default None
        原始样本协方差信息秩；为 ``None`` 时不检查样本秩条件。
    has_prior : bool, default False
        是否提供非空 prior；为真时在通过基本非空检查后允许拟合，但状态标
        记为 prior 约束，不宣称数据可辨识。

    Returns
    -------
    tuple[bool, str]
        ``(是否允许进入拟合, 原因/状态字符串)``。按检查顺序：
        1. ``n_data<=0 or effective_rank<=0`` →
           ``(False, "fit has no data degrees of freedom")``；
        2. ``sample_rank is not None and sample_rank<=0`` →
           ``(False, "sample covariance has no fluctuating mode")``；
        3. ``has_prior`` →
           ``(True, "prior_constrained: data identifiability not established")``；
        4. ``n_data<=n_params`` →
           ``(False, f"Ndata={n_data} must exceed Nparam={n_params}")``；
        5. ``effective_rank<=n_params`` →
           ``(False, f"fit data dof={effective_rank} must exceed Nparam={n_params}")``；
        6. ``sample_rank is not None and sample_rank<n_params`` →
           ``(False, f"sample covariance rank={sample_rank} is below Nparam={n_params}")``；
        7. 全部通过 → ``(True, "identifiable")``。

    Notes
    -----
    1. 布尔值保持既有“是否允许进入拟合”语义；prior 分支允许参数数超过
       数据自由度，但明确返回 ``prior_constrained``。
    2. 顺序重要：前两条（无数据自由度/无涨落模）先于 prior 分支，即使有
       prior 也不会放行全零数据/无样本协方差涨落的情况。
    3. ``sample_rank=None`` 时跳过 2、6 两条样本秩校验。
    4. ``n_data`` 等参数不做类型检查，传入非正数按条件判定。
    """
    # 可辨识门按顺序短路：无数据自由度/无样本涨落优先于 prior 放行
    if n_data <= 0 or effective_rank <= 0:
        return False, "fit has no data degrees of freedom"
    if sample_rank is not None and sample_rank <= 0:
        return False, "sample covariance has no fluctuating mode"
    # prior 分支放行参数数/秩比较，但只标记 prior_constrained，不宣称数据可辨识
    if has_prior:
        return True, "prior_constrained: data identifiability not established"
    # 无 prior 时必须同时满足 Ndata>Nparam、effective_rank>Nparam、sample_rank>=Nparam
    if n_data <= n_params:
        return False, f"Ndata={n_data} must exceed Nparam={n_params}"
    if effective_rank <= n_params:
        return (
            False,
            f"fit data dof={effective_rank} must exceed Nparam={n_params}",
        )
    if sample_rank is not None and sample_rank < n_params:
        return (
            False,
            f"sample covariance rank={sample_rank} is below "
            f"Nparam={n_params}",
        )
    return True, "identifiable"


def calc_chi2(y_data: np.ndarray, y_fit: np.ndarray, cov: np.ndarray,
              svdcut: Union[float, str, None] = None) -> float:
    """计算 Hermitian 协方差度量下的卡方 ``diff† C⁻¹ diff``（支持 SVD 调节）。

    Parameters
    ----------
    y_data, y_fit : np.ndarray
        数据与模型预测数组；必须形状完全相同（可为任意维，展平后作为
        残差向量）。通常为实数组，但复数残差允许。
    cov : np.ndarray, shape (N, N)
        与展平残差长度匹配的协方差矩阵（Hermitian/PSD）。
    svdcut : float | str | None, default None
        SVD 调节参数，语义见模块文档；``None`` 不调节且要求协方差严格正定。

    Returns
    -------
    float
        实数卡方值（``real_if_close`` 后转 Python float）。

    Raises
    ------
    ValueError
        * ``y_data`` 与 ``y_fit`` 形状不一致：``y_data and y_fit must have
          the same shape``；
        * 残差非数值/非有限：``calc_chi2 residual must contain only finite
          numeric values`` / ``calc_chi2 residual must contain only finite
          values``；
        * 协方差非法（来自 ``_correlation_eigensystem``）或形状不等于
          ``(N,N)``：``cov shape must match flattened data size``；
        * 非 ``None`` 调节但存在零对角：``calc_chi2 requires positive
          covariance diagonal``；
        * 卡方结果虚部非可忽略：``Hermitian chi2 has a non-negligible
          imaginary part``；
        * ``svdcut`` 非法（来自 ``_validate_svdcut``）。
    np.linalg.LinAlgError
        * ``svdcut=None`` 且协方差最小本征值 ``<=0``：
          ``svdcut=None requires a strictly positive definite covariance``；
        * 非负 ``svdcut`` 下调节后仍存在本征值 ``<=0``：
          ``regulated covariance is singular``。

    Notes
    -----
    1. 残差先有限性校验，再展平；协方差经相关矩阵本征系统分解得到
       ``matrix, active, eigval, eigvec, std``。
    2. ``svdcut=None``：对 Hermitian 矩阵做 ``eigvalsh`` 判断严格正定
       （``min>0``），随后直接 ``solve(matrix, diff)`` 计算二次型。
    3. 非 ``None``（包括 0/正/负）：
       先要求 ``all(active)``（对角全正）；``transformed =
       eigvec.conj().T @ (diff/std)``；
       * ``svdcut>=0``：截断/抬升阈值 ``cutoff = svdcut·largest``，
         ``regulated = maximum(eigval, cutoff)``，``chi2 =
         sum(|t_i|²/regulated)``；若 regulated 存在 ``<=0`` 抛
         ``LinAlgError``；
       * ``svdcut<0``：``retained = eigval >= |svdcut|·largest``，
         ``chi2 = sum_{retained} |t_i|²/eigval_i``（不检查 eigval 为 0；
         若 largest=0 的极端退化情形可能产生除零告警）。
    4. 标准用法：与 ``calc_chi2_dof`` 搭配得到 ``chi2/dof``；注意
       ``svdcut=0`` 走非负分支（保留阈值 0，可能因零本征值报奇异）而非
       ``svdcut=None`` 路径。
    """
    # 残差先做形状一致与有限性校验，再展平进行相关本征基卡方计算
    data = np.asarray(y_data)
    fitted = np.asarray(y_fit)
    if data.shape != fitted.shape:
        raise ValueError("y_data and y_fit must have the same shape")
    with np.errstate(invalid="ignore", over="ignore"):
        diff = (data - fitted).reshape(-1)
    try:
        residual_is_finite = np.isfinite(diff).all()
    except TypeError as error:
        raise ValueError(
            "calc_chi2 residual must contain only finite numeric values"
        ) from error
    if not residual_is_finite:
        raise ValueError("calc_chi2 residual must contain only finite values")
    # 协方差矩阵必须与展平残差等维；内部校验 Hermitian/PSD 并得到相关本征系统
    matrix, active, eigval, eigvec, std = _correlation_eigensystem(cov)
    if matrix.shape != (diff.size, diff.size):
        raise ValueError("cov shape must match flattened data size")

    if svdcut is None:
        # svdcut=None：要求完整协方差严格正定（最小本征值>0）
        if np.min(np.linalg.eigvalsh(matrix), initial=np.inf) <= 0.0:
            raise np.linalg.LinAlgError(
                "svdcut=None requires a strictly positive definite covariance"
            )
        chi2 = diff.conj() @ np.linalg.solve(matrix, diff)
    else:
        svdcut = _validate_svdcut(svdcut)
        if not np.all(active):
            raise ValueError("calc_chi2 requires positive covariance diagonal")
        # 残差变换到相关矩阵本征基：t = V† (diff/std)
        transformed = eigvec.conj().T @ (diff / std)
        cutoff = abs(svdcut) * max(float(eigval[-1]), 0.0)
        # 非负 svdcut（含0）：本征值下限抬升到 cutoff 后求平方和；负值只保留大模
        if svdcut >= 0.0:
            # 正/0 cut 把极小本征值抬到 cutoff（注意 cutoff=0 且奇异仍会报错）
            regulated = np.maximum(eigval, cutoff)
            if np.any(regulated <= 0.0):
                raise np.linalg.LinAlgError("regulated covariance is singular")
            chi2 = np.sum(np.abs(transformed) ** 2 / regulated)
        else:
            # 负 cut 分支：仅对保留模态的 |t|²/λ 求和（λ 来自 cutoff>=0 的保留集）
            retained = eigval >= cutoff
            chi2 = np.sum(np.abs(transformed[retained]) ** 2 / eigval[retained])

    # Hermitian 卡方应为实；仅容忍浮点级虚部，否则报错
    chi2 = np.real_if_close(chi2)
    if np.iscomplexobj(chi2):
        raise ValueError("Hermitian chi2 has a non-negligible imaginary part")
    return float(chi2)


def calc_chi2_dof(y_data: np.ndarray, y_fit: np.ndarray, cov: np.ndarray,
                  n_params: int,
                  svdcut: Union[float, str, None] = None):
    """计算约化卡方 ``chi2/dof``，自由度按调节后有效秩减去参数数。

    Parameters
    ----------
    y_data, y_fit : np.ndarray
        数据与拟合值（形状须一致，通常一维）。
    cov : np.ndarray, shape (N, N)
        协方差矩阵。
    n_params : int
        拟合参数个数。
    svdcut : float | str | None, default None
        SVD 调节参数。

    Returns
    -------
    tuple[float, float, int]
        ``(chi2_dof, chi2, dof)``：约化卡方、原始卡方与有效自由度
        ``dof = covariance_effective_rank(cov, svdcut) - n_params``。

    Raises
    ------
    ValueError
        ``dof <= 0`` 时抛 ``calc_chi2_dof requires positive effective dof``；
        以及 ``covariance_effective_rank``/``calc_chi2`` 的所有校验错误。

    Notes
    -----
    * 先计算有效秩与 dof 并校验，再计算卡方；协方差本征分解实际会发生
      两次（一次秩计算、一次 ``calc_chi2``）。
    * dof 使用与 ``gvar/lsqfit`` 一致的有效秩语义，不是简单 ``N -
      n_params``；正 ``svdcut`` 下可能更保守/更多，负值时更少。
    * 返回顺序为约化值在前、原始 chi2 与 dof 在后。
    """
    # 自由度 = 调节后有效秩 - 参数个数；先校验 dof>0 再算卡方
    dof = covariance_effective_rank(cov, svdcut) - n_params
    if dof <= 0:
        raise ValueError("calc_chi2_dof requires positive effective dof")
    chi2 = calc_chi2(y_data, y_fit, cov, svdcut)
    return chi2 / dof, chi2, dof


def _require_finite_array(name: str, values) -> np.ndarray:
    """将输入转为数组并拒绝非数值/非有限内容（内部通用校验）。

    Parameters
    ----------
    name : str
        用于错误消息的字段名称（如 ``"model output"``）。
    values : array-like
        待校验输入。

    Returns
    -------
    np.ndarray
        ``np.asarray(values)`` 的结果；不检查具体 shape/dtype（数值/复数/
        布尔等只要 ``np.isfinite`` 可作用于其且全真即通过；空数组视为通过）。

    Raises
    ------
    ValueError
        * ``np.isfinite`` 抛 ``TypeError``（如字符串/对象数组）：
          ``f"{name} must contain only finite numeric values"``（保留原异常为
          ``__cause__``）；
        * 存在 NaN/Inf：``f"{name} must contain only finite values"``。

    Notes
    -----
    只做类型可有限性检查，不转换 dtype；调用方若需要特定 dtype/形状负责
    另外校验。对象数组可能被 ``np.asarray`` 保留为 object 后由 np.isfinite
    抛 ``TypeError``（若对象是数值仍可能被接受，视 numpy 版本行为）。
    """
    # 统一转数组；np.isfinite 对非数值抛 TypeError -> 转成 ValueError（保留 cause）
    array = np.asarray(values)
    try:
        finite = np.isfinite(array).all()
    except TypeError as error:
        raise ValueError(
            f"{name} must contain only finite numeric values"
        ) from error
    if not finite:
        raise ValueError(f"{name} must contain only finite values")
    return array


def _evaluate_finite_model(
    model: Callable,
    x_coor,
    parameters: dict,
    n_data: int,
) -> np.ndarray:
    """调用模型并强制输出满足拟合向量的形状与有限性契约（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``。
    x_coor
        传给模型的自变量（列表/数组，类型由调用方约定）。
    parameters : dict
        参数字典。
    n_data : int
        期望输出长度（数据点数）。

    Returns
    -------
    np.ndarray, shape (n_data,)
        模型输出（保留其 dtype；可为复数）。

    Raises
    ------
    ValueError
        * 输出非数值/含非有限值（由 ``_require_finite_array("model output",
          ...)`` 抛出）；
        * 输出 shape 不等于 ``(n_data,)``：
          ``model output size/shape must match the number of y_coor data
          points``。
    其他异常
        模型自身抛出的异常原样传播。

    Notes
    -----
    要求严格一维长度 n_data；标量输出、二维输出（即使总元素数相同）都会
    被拒绝。该检查在 ``fit``/``fit_central`` 的初值、拟合点重算及数值
    Jacobian 的每个扰动点都会执行。
    """
    # 模型输出契约：必须是长度 Ndata 的一维有限数值向量（标量/多维均拒绝）
    output = _require_finite_array(
        "model output", model(x_coor, parameters))
    if output.shape != (n_data,):
        raise ValueError(
            "model output size/shape must match the number of y_coor data points"
        )
    return output


def _whiten_model_jacobian(
    jacobian: np.ndarray,
    cov: np.ndarray,
    svdcut: Union[float, str, None],
    metric: Optional[_JacobianMetric] = None,
) -> np.ndarray:
    """将模型 Jacobian 投影到协方差白化度量下的非零模态坐标（内部辅助）。

    Parameters
    ----------
    jacobian : np.ndarray, shape (Ndata, Nparam)
        模型参数 Jacobian（行对应数据/观测，列对应参数）；可为复数。
    cov : np.ndarray, shape (Ndata, Ndata)
        协方差矩阵；当 ``metric`` 为 None 时用于构造。
    svdcut : float | str | None
        SVD 调节参数。
    metric : _JacobianMetric | None, default None
        预计算的白化度量；提供时跳过协方差分解（多样本复用）。

    Returns
    -------
    np.ndarray, shape (N_retained, Nparam)
        白化后的 Jacobian：先对活跃行做
        ``eigvec† @ (J_active / std[:,None])``（相关矩阵本征基投影），
        再取 ``retained`` 模态行并除以 ``sqrt(denominators)[:,None]``；
        无活跃分量或 denominators 为空时返回 ``(0,Nparam)`` 的空数组
        （dtype 同 jacobian）。

    Raises
    ------
    ValueError
        * 协方差/``svdcut`` 非法（构造 metric 时）；
        * ``jacobian.shape[0]`` 不等于协方差维数：
          ``model Jacobian row count must match covariance size``。
    np.linalg.LinAlgError
        度量分母非正（来自 ``_prepare_jacobian_metric``）。

    Notes
    -----
    返回矩阵的行数为实际保留模态数，而非原 Ndata；随后在
    ``_jacobian_matrix_rank`` 中按列归一化并对实/虚部堆叠求秩。
    """
    # 复用预计算白化度量（fit 每个样本共享）；未提供时现场分解协方差
    if metric is None:
        metric = _prepare_jacobian_metric(
            _correlation_eigensystem(cov), svdcut)
    if jacobian.shape[0] != metric.matrix.shape[0]:
        raise ValueError("model Jacobian row count must match covariance size")
    if not np.any(metric.active):
        return np.empty((0, jacobian.shape[1]), dtype=jacobian.dtype)

    # 投影到活跃分量的相关矩阵本征基：先除以活跃对角标准差，再旋转
    projected = metric.eigvec.conj().T @ (
        jacobian[metric.active] / metric.std[:, None])
    if metric.denominators.size == 0:
        return np.empty((0, jacobian.shape[1]), dtype=jacobian.dtype)
    # 按 svdcut 保留模态并除以 sqrt(denominators)，得到白化 Jacobian（行=有效模态）
    return projected[metric.retained] / np.sqrt(metric.denominators)[:, None]


def _relative_column_change(first: np.ndarray, second: np.ndarray) -> float:
    """计算两个向量（列差分解）之间的尺度无关相对变化。

    Parameters
    ----------
    first, second : np.ndarray
        同形状（通常同长度）的向量，例如相邻步长的中心差分列或同一探针的
        前向/后向差分列。

    Returns
    -------
    float
        ``||second-first||_2 / max(||first||_2, ||second||_2, tiny)``，
        其中 ``tiny = np.finfo(float64).tiny``；两向量皆零时为 0；若恰好
        一个为零则为 1。

    Notes
    -----
    使用 2-范数，对整体缩放不敏感；用于判断单边一致性
    （``JACOBIAN_SIDE_RTOL=1e-2``）和相邻步长中心差分稳定性
    （``JACOBIAN_STABILITY_RTOL=1e-3``）。
    """
    numerator = np.linalg.norm(second - first)
    # 以较大范数（下限 tiny）为分母，尺度无关；两零向量返回 0，单零返回 1
    denominator = max(
        np.linalg.norm(first), np.linalg.norm(second),
        np.finfo(np.float64).tiny,
    )
    return float(numerator / denominator)


@dataclass(frozen=True)
class _FiniteDifferenceProbe:
    """单个参数、单个步长下的有限差分探测结果（frozen dataclass）。

    Attributes
    ----------
    h : float
        该档扰动的步长。
    forward : np.ndarray
        前向单边差分 ``(model(p+h) - base)/h``。
    backward : np.ndarray
        后向单边差分 ``(base - model(p-h))/h``。
    central : np.ndarray
        中心差分 ``(model(p+h) - model(p-h))/(2h)``。

    Notes
    -----
    三个向量均要求有限，由 ``_finite_difference_probe`` 在构造前检验；
    该记录用于判断驻点、折点与稳定性，不直接作为最终导数输出（最终取
    某个稳定中心的 ``central``）。
    """

    h: float
    forward: np.ndarray
    backward: np.ndarray
    central: np.ndarray


def _real_parameter_scalar(parameters: dict, name: str) -> float:
    """校验并取出单个实数标量参数值（内部辅助）。

    Parameters
    ----------
    parameters : dict
        参数字典。
    name : str
        参数名。

    Returns
    -------
    float
        ``parameters[name]`` 的实标量值；若为复数（array/scalar）且虚部
        绝对值 ``>0`` 则拒绝，虚部为 0 的复数接受并取实部。

    Raises
    ------
    KeyError
        ``parameters`` 缺少 ``name``。
    ValueError
        * 参数非数值/非有限（来自 ``_require_finite_array``）；
        * 数组元素数 ``size != 1``：``f"fit parameter {name} must be a
          scalar"``；
        * 复数虚部非零：``f"fit parameter {name} must be real for numerical
          Jacobian"``；
        * 转换为 float 后非有限：``f"fit parameter {name} must contain only
          finite values"``。

    Notes
    -----
    接受任意 shape 但元素数为 1 的数组（如 ``[[v]]``）；数值 Jacobian 只对
    实参数做扰动（即使 Jacobian 的协方差度量是复 Hermitian）。解析
    Jacobian 路径也会对每个参数调用本函数做同样的实标量校验。
    """
    # 数值差分仅允许实标量参数：复数虚部须为 0，其他参数由调用方另行处理
    value_array = _require_finite_array(
        f"fit parameter {name}", parameters[name])
    if value_array.size != 1:
        raise ValueError(f"fit parameter {name} must be a scalar")
    value = value_array.reshape(-1)[0]
    if np.iscomplexobj(value):
        if abs(float(np.imag(value))) > 0.0:
            raise ValueError(
                f"fit parameter {name} must be real for numerical Jacobian"
            )
        value = np.real(value)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"fit parameter {name} must contain only finite values")
    return value


def _finite_difference_probe(
    model: Callable,
    x_coor,
    parameters: dict,
    name: str,
    n_data: int,
    value: float,
    h: float,
    base_output: np.ndarray,
) -> Optional[_FiniteDifferenceProbe]:
    """对单个实参数在给定步长 ``h`` 下计算三套有限差分估计（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``。
    x_coor
        模型自变量。
    parameters : dict
        当前参数字典（不修改）。
    name : str
        被扰动参数名。
    n_data : int
        输出长度。
    value : float
        当前参数值（已由 ``_real_parameter_scalar`` 校验为实标量）。
    h : float
        扰动步长（非零有限）。
    base_output : np.ndarray, shape (n_data,)
        基准模型输出 ``model(x_coor, parameters)``。

    Returns
    -------
    _FiniteDifferenceProbe | None
        成功时返回含 ``h/forward/backward/central`` 的记录；下列情况返回
        ``None``：
        * ``value±h`` 溢出为非有限；
        * 前向与后向响应均严格为零（``any(|response|>0)`` 都为假）；
        * ``forward``/``backward``/``central`` 任一含非有限值。

    Raises
    ------
    ValueError / TypeError / 模型异常
        对 ``p±h`` 调用 ``_evaluate_finite_model`` 时的形状/有限性/类型错误
        会**有意向上传播**（注释同源码），不转为 None。

    Notes
    -----
    * 用字典浅拷贝构造 ``±h`` 参数，其他键保持原值；不修改输入字典。
    * 响应定义：``plus_response = f(p+h)-f(p)``；
      ``minus_response = f(p)-f(p-h)``；
      ``forward = plus_response/h``、``backward = minus_response/h``、
      ``central = (f(p+h)-f(p-h))/(2h)``。
    * 溢出风险计算在 ``np.errstate(over='ignore', invalid='ignore')`` 下，
      非有限差分直接丢弃该档。
    """
    with np.errstate(over="ignore", invalid="ignore"):
        plus_value = value + h
        minus_value = value - h
    # 计算 ±h 扰动值；任一侧非有限则本档探针返回 None（跳过该步长）；errstate 忽略溢出/无效告警
    if not np.isfinite(plus_value) or not np.isfinite(minus_value):
        return None

    plus_parameters = dict(parameters)
    minus_parameters = dict(parameters)
    plus_parameters[name] = plus_value
    minus_parameters[name] = minus_value

    # 扰动点求值的校验异常有意向调用方逃逸（不转为 None）
    # 扰动点模型输出按严格契约校验；此处校验异常有意向上传播（不当作无响应）
    forward_output = _evaluate_finite_model(
        model, x_coor, plus_parameters, n_data)
    backward_output = _evaluate_finite_model(
        model, x_coor, minus_parameters, n_data)
    plus_response = forward_output - base_output
    minus_response = base_output - backward_output
    if (not np.any(np.abs(plus_response) > 0.0)
            and not np.any(np.abs(minus_response) > 0.0)):
        return None

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # 单边前向/后向与中心差分；分母 h 非零，errstate 忽略溢出/除零告警后拒收非有限
        forward = plus_response / h
        backward = minus_response / h
        central = (forward_output - backward_output) / (2.0 * h)
    if (not np.isfinite(forward).all()
            or not np.isfinite(backward).all()
            or not np.isfinite(central).all()):
        return None
    return _FiniteDifferenceProbe(h, forward, backward, central)


def _probe_scale_norm(probe: _FiniteDifferenceProbe) -> float:
    """计算探针记录的尺度范数，用于识别向驻点收敛的残差行为。

    Parameters
    ----------
    probe : _FiniteDifferenceProbe
        单档差分结果。

    Returns
    -------
    float
        ``max(||forward||_2, ||backward||_2, ||central||_2)``。

    Notes
    -----
    作为步长阶梯上的“响应幅度”，其对数随 ``log(h)`` 的斜率用于区分光滑
    驻点（正幂 ``h^q``）与折点（``O(h^0)`` 非零极限）或平坦噪声。
    """
    # 以三个差分列的最大 2-范数作为该档响应尺度，用于驻点幂律判断
    return max(
        float(np.linalg.norm(probe.forward)),
        float(np.linalg.norm(probe.backward)),
        float(np.linalg.norm(probe.central)),
    )


def _looks_like_stationary_point(probes: List[_FiniteDifferenceProbe]) -> bool:
    """根据步长阶梯上的差分范数判断参数是否位于“驻点”（内部辅助）。

    Parameters
    ----------
    probes : list[_FiniteDifferenceProbe]
        按步长递增顺序收集的探针结果。

    Returns
    -------
    bool
        满足以下条件返回 ``True``，否则 ``False``：
        1. ``len(probes) >= 3``；
        2. 取前 ``min(5, len(probes))`` 个探针，其 ``_probe_scale_norm`` 均
           ``> tiny``；
        3. 相邻对数斜率
           ``diff(log(norms))/diff(log(h))`` 全部有限；
        4. 所有斜率 ``>= 0.5``（正幂收敛，排除 ``O(h^0)`` 非零折点极限与
           剧烈噪声），且斜率中位数 ``<= 8.0``（排除过度平坦/数值噪声导致
           的异常陡峭幂）。

    Raises
    ------
    本函数不显式抛异常；非正步长/非有限范数通过上述条件返回 False
    （``log`` 也在 ``errstate(divide/invalid ignore)`` 下计算）。

    Notes
    -----
    只有满足驻点条件时才把数值 Jacobian 列判为 0；普通常数模型/黑盒无响应
    时 ``_finite_difference_probe`` 直接返回 None，根本不会收集到探针，不会
    走此分支（从而避免把“探测不到”误判为精确零导数）。
    """
    if len(probes) < 3:
        return False
    # 只取最小若干档（最多5个）做 log-log 斜率拟合，至少3档才判断
    candidate = probes[:min(5, len(probes))]
    norms = np.asarray([_probe_scale_norm(probe) for probe in candidate])
    steps = np.asarray([probe.h for probe in candidate])
    if np.any(norms <= np.finfo(np.float64).tiny):
        return False
    with np.errstate(divide="ignore", invalid="ignore"):
        # 相邻档斜率 d log(norm) / d log(h)；光滑驻点应呈正幂 h^q 收敛
        slopes = np.diff(np.log(norms)) / np.diff(np.log(steps))
    if not np.isfinite(slopes).all():
        return False
    # 光滑驻点残差随步长呈正幂 h^q（q>0）收敛；折点则呈现
    # O(h^0) 的非零单侧极限。斜率下界同时排除被误判为驻点的
    # 平坦噪声估计。
    # 全斜率 >=0.5 排除 O(h^0) 折点/平坦噪声；中位 <=8 排除过度陡峭的异常波动
    return bool(np.all(slopes >= 0.5) and np.median(slopes) <= 8.0)


def _has_far_parameter_response(
    model: Callable,
    x_coor,
    parameters: dict,
    name: str,
    n_data: int,
    value: float,
    base_output: np.ndarray,
) -> bool:
    """用宽幅非导数探针区分“精确独立参数”与“被舍入吞掉的微小列”（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``。
    x_coor
        模型自变量。
    parameters : dict
        当前参数字典。
    name : str
        参数名。
    n_data : int
        期望输出长度。
    value : float
        当前参数值（实标量）。
    base_output : np.ndarray, shape (n_data,)
        基准模型输出。

    Returns
    -------
    bool
        若在宽幅扰动阶梯中任一侧输出相对 ``base_output`` 出现 ``any(|Δ|>0)``
        的变化，返回 ``True``；所有档均无变化/不可用则返回 ``False``。

    Raises
    ------
    ValueError / TypeError
        内嵌 ``dependency_output`` 在输出形状不等于 ``(n_data,)`` 或含
        非数值元素/底层不可量化错误时抛出；模型自身异常传播。

    Notes
    -----
    1. 尺度 ``scale = max(1.0, abs(value))``，指数序列
       ``(0, 8, 16, 24, 32, 40, 52)``；每档
       ``h = scale * 2**exponent``，分别探测 ``value±h``（溢出/非有限跳过）。
       最大扰动远大于局部差分步长，用于让“只在小数末位才有响应”的参数
       显现。
    2. ``True`` 只作为“numerically indeterminate”的证据，**绝非导数估计**；
       响应低于本地浮点分辨率的参数最终仍由调用方抛
       ``ValueError`` 并建议提供解析 Jacobian。
    3. ``dependency_output`` 对非有限模型输出返回 ``None``（不使用该侧作为
       证据），但形状/类型错误仍抛；详见其文档。
    """
    # 宽幅探针专用模型求值：非有限输出视为不可用证据（None），形状/类型错误仍报错
    def dependency_output(candidate_parameters):
        """宽幅探针专用模型求值：非有限输出视为“不可用证据”而非拟合失败
        （``_has_far_parameter_response`` 的内嵌辅助）。

        Parameters
        ----------
        candidate_parameters : dict
            含宽幅扰动后参数值的字典。

        Returns
        -------
        np.ndarray | None
            形状正确且全有限的输出数组；输出含 NaN/Inf 时返回 ``None``。

        Raises
        ------
        ValueError
            * 输出 shape 不等于 ``(n_data,)``：
              ``model output size/shape must match the number of y_coor data
              points``；
            * 输出元素非数值（``np.isfinite`` 抛 ``TypeError``）：
              ``model output must contain only finite numeric values``。

        Notes
        -----
        与严格局部探测不同：宽幅扰动可能把模型推出有限定义域（例如 exp 溢出），
        此时不能把它当输入契约错误，只把该档视为不可用证据；但形状/类型违反
        仍直接报错。求值在
        ``np.errstate(over='ignore', invalid='ignore', divide='ignore')`` 下进行。
        """
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            output = np.asarray(model(x_coor, candidate_parameters))
        if output.shape != (n_data,):
            raise ValueError(
                "model output size/shape must match the number of "
                "y_coor data points"
            )
        try:
            finite = np.isfinite(output).all()
        except TypeError as error:
            raise ValueError(
                "model output must contain only finite numeric values"
            ) from error
        return output if finite else None

    # 宽幅扰动从 1*scale 起按 2^8 指数放大到 2^52，用于区分独立参数与被舍入吞掉的微小列
    scale = max(1.0, abs(value))
    # 注意这些宽幅响应只作为 numerically indeterminate 证据，绝不当作导数估计
    for exponent in (0, 8, 16, 24, 32, 40, JACOBIAN_DIAGNOSTIC_EXPONENT):
        with np.errstate(over="ignore", invalid="ignore"):
            h = scale * (2.0 ** exponent)
            plus_value = value + h
            minus_value = value - h
        if (not np.isfinite(h) or not np.isfinite(plus_value)
                or not np.isfinite(minus_value)):
            continue
        plus_parameters = dict(parameters)
        minus_parameters = dict(parameters)
        plus_parameters[name] = plus_value
        minus_parameters[name] = minus_value
        plus_output = dependency_output(plus_parameters)
        minus_output = dependency_output(minus_parameters)
        if ((plus_output is not None
             and np.any(np.abs(plus_output - base_output) > 0.0))
                or (minus_output is not None
                    and np.any(np.abs(base_output - minus_output) > 0.0))):
            return True
    return False


def _finite_difference_column(
    model: Callable,
    x_coor,
    parameters: dict,
    name: str,
    n_data: int,
    base_output: Optional[np.ndarray] = None,
) -> np.ndarray:
    """用多尺度有限差分估计单个实参数列，并分类驻点/折点/不可辨识（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``。
    x_coor
        模型自变量。
    parameters : dict
        当前参数（不修改，内部浅拷贝扰动）。
    name : str
        参数名；按 ``_real_parameter_scalar`` 校验为实标量。
    n_data : int
        观测数/模型输出长度。
    base_output : np.ndarray | None, default None
        基准模型输出；``None`` 时先调用 ``_evaluate_finite_model`` 计算。

    Returns
    -------
    np.ndarray, shape (n_data,)
        * 若找到稳定相邻差分对：返回该对中较大步长的 ``central`` 列
          （从全部稳定候选中选“最差相对误差”最小者）；
        * 若判别为驻点：返回全零列（dtype
          ``np.result_type(base_output.dtype, np.float64)``，保留复数输出
          的可能性）。

    Raises
    ------
    ValueError
        以下分类失败异常（消息包含参数名 ``name``）：
        * 折点：至少 3 个有限探针且前最多 4 个探针的单边相对差均
          ``> JACOBIAN_SIDE_RTOL(1e-2)`` →
          ``model is nondifferentiable at parameter {name}: left/right
          finite differences disagree (kink)``；
        * 已有有限探针但无稳定对且非驻点 → ``model Jacobian column for
          parameter {name} is numerically indeterminate: no stable real
          finite-difference derivative was resolved``；
        * 连有限探针都无 → 再经 ``_has_far_parameter_response`` 判断，
          消息尾部为 ``response is below the local floating-point
          resolution`` 或 ``no finite black-box probe can prove an exactly
          zero local column``，均提示 ``provide an analytic Jacobian``。
    ValueError / TypeError / 模型异常
        ``_real_parameter_scalar`` 失败、扰动点 ``_evaluate_finite_model``
        的校验失败或模型自身异常原样传播。

    Notes
    -----
    1. 基步长 ``base_step = JACOBIAN_RELATIVE_STEP *
       max(1.0, |value|)``，其中 ``JACOBIAN_RELATIVE_STEP =
       cbrt(float64 eps) ≈ 6.055e-6``；指数遍历
       ``-16, -15, ..., 16`` 共 33 档 ``h = base_step·2^exp``。
    2. 每档调用 ``_finite_difference_probe``；若返回 None（无响应/非有限）
       跳过记录。
    3. 从第 2 个有效探针起检查相邻两档：
       ``prev_side = rel_change(prev.forward, prev.backward)``、
       ``cur_side = rel_change(cur.forward, cur.backward)``；
       两者均 ``<= JACOBIAN_SIDE_RTOL`` 且
       ``stability = rel_change(prev.central, cur.central) <=
       JACOBIAN_STABILITY_RTOL`` 时，将
       ``(max(prev_side, cur_side, stability), cur.central)`` 加入候选；
       最终取评分最小者在第 [1] 位的 ``cur.central``。这样兼顾小步长的
       舍入误差与大步长的截断（曲率）误差。
    4. 无稳定候选时：先 ``_looks_like_stationary_point(probes)`` 判驻点返回
       零列；否则若折点条件成立报折点；否则若有探针报 indeterminate；
       若无探针走宽幅探针对话。
    5. 该函数只做逐参数列估计；列白化/归一化/秩由调用方完成。
    """
    value = _real_parameter_scalar(parameters, name)
    if base_output is None:
        base_output = _evaluate_finite_model(model, x_coor, parameters, n_data)
    # 基步长随 |value| 放大；指数阶梯覆盖 2^-16 到 2^16 共33档，平衡舍入与截断误差
    base_step = JACOBIAN_RELATIVE_STEP * max(1.0, float(abs(value)))

    # 收集有效探针，并在相邻两档同时满足单边一致(<=1e-2)与中心稳定(<=1e-3)时候选
    probes: List[_FiniteDifferenceProbe] = []
    stable_candidates = []
    # 遍历局部步长阶梯：过小步长受舍入主导，过大步长受模型曲率截断主导
    for exponent in range(
            JACOBIAN_LOCAL_MIN_EXPONENT,
            JACOBIAN_LOCAL_MAX_EXPONENT + 1):
        h = base_step * (2.0 ** exponent)
        probe = _finite_difference_probe(
            model, x_coor, parameters, name, n_data, value, h, base_output)
        if probe is None:
            continue
        probes.append(probe)
        if len(probes) < 2:
            continue
        previous, current = probes[-2:]
        previous_side = _relative_column_change(
            previous.forward, previous.backward)
        current_side = _relative_column_change(
            current.forward, current.backward)
        # 稳定条件：前/后向单边差相对变化 <=1e-2 且相邻中心差分变化 <=1e-3
        if (previous_side <= JACOBIAN_SIDE_RTOL
                and current_side <= JACOBIAN_SIDE_RTOL
                and _relative_column_change(
                    previous.central, current.central)
                <= JACOBIAN_STABILITY_RTOL):
            stability = _relative_column_change(
                previous.central, current.central)
            stable_candidates.append((
                max(previous_side, current_side, stability),
                current.central,
            ))

    if stable_candidates:
        # 第一个可接受的相邻步长对可能仍落在相消主导的
        # 过小步长区间。因此在完整步长阶梯中选最均衡者：曲率使
        # 大步长的单边误差增长，而舍入噪声使
        # 过小步长的中心差分抖动；最终取综合相对误差最小的候选。
    # 在全部稳定相邻对中取“最差相对误差”最小者，并返回较大步长那档的 central 列
        return min(stable_candidates, key=lambda item: item[0])[1]

    # 无稳定差分时，先检查是否呈幂律 h^q (q>0) 收敛的驻点：是则返回解析零列
    if _looks_like_stationary_point(probes):
        return np.zeros(
            n_data, dtype=np.result_type(base_output.dtype, np.float64))

    # 至少3档且前最多4档单边差全部 >1e-2 -> 左右导数不一致的折点（不可微）
    if (len(probes) >= 3
            and all(
                _relative_column_change(
                    probe.forward, probe.backward) > JACOBIAN_SIDE_RTOL
                for probe in probes[:min(4, len(probes))]
            )):
        raise ValueError(
            f"model is nondifferentiable at parameter {name}: "
            "left/right finite differences disagree (kink)"
        )

    if probes:
        raise ValueError(
            f"model Jacobian column for parameter {name} is "
            "numerically indeterminate: no stable real finite-difference "
            "derivative was resolved"
        )
    # 无任何有限探针时，用宽幅非导数探针区分“响应低于浮点分辨率”与“黑盒无法证明精确零列”
    far_response = _has_far_parameter_response(
        model, x_coor, parameters, name, n_data, value, base_output)
    detail = (
        "response is below the local floating-point resolution"
        if far_response else
        "no finite black-box probe can prove an exactly zero local column"
    )
    raise ValueError(
        f"model Jacobian column for parameter {name} is "
        f"numerically indeterminate: {detail}; provide an analytic Jacobian"
    )


def _jacobian_matrix_rank(
    jacobian: np.ndarray,
    cov: np.ndarray,
    svdcut: Union[float, str, None],
    metric: Optional[_JacobianMetric] = None,
) -> int:
    """在协方差白化度量下计算实参数模型 Jacobian 矩阵的数值秩（内部辅助）。

    Parameters
    ----------
    jacobian : np.ndarray, shape (Ndata, Nparam)
        已校验有限性的模型 Jacobian（列顺序同参数顺序；可复数）。
    cov : np.ndarray
        协方差矩阵。
    svdcut : float | str | None
        SVD 调节参数。
    metric : _JacobianMetric | None, default None
        预计算白化度量（多样本复用）。

    Returns
    -------
    int
        数值秩（0 到 ``min(Nparam, 2·N_retained)``）；白化后无模态时为 0。

    Raises
    ------
    ValueError
        协方差/``svdcut`` 非法或行数不匹配（来自
        ``_whiten_model_jacobian``）。
    np.linalg.LinAlgError
        度量分母非正。

    Notes
    -----
    1. 先白化：``whitened (N_retained, Nparam)``；若空返回 0。
    2. 列归一化：``column_norm = ||whitened||_2``（axis=0）；仅对
       ``>tiny`` 的列缩放为单位范数，零列保持 0（因此参数尺度不影响秩，
       同时真正零列不贡献秩）。
    3. 因参数是**实数**，即使白化度量（Hermitian/复数）是复数，也将
       ``real`` 与 ``imag`` 部分上下堆叠为 ``(2·N_retained, Nparam)`` 矩阵；
       实矩阵时 imag 全 0，不改变奇异值。
    4. ``np.linalg.svd(rank_matrix, compute_uv=False)`` 得奇异值；阈值
       ``s_max · max(shape) · JACOBIAN_RANK_RTOL``
       （``JACOBIAN_RANK_RTOL = sqrt(eps) ≈ 1.49e-8``）；统计严格大于阈值
       的奇异值个数。若奇异值数组为空（例如 Nparam=0）返回 0。
    """
    whitened = _whiten_model_jacobian(
        jacobian, cov, svdcut, metric=metric)
    if whitened.shape[0] == 0:
        return 0

    # 每列先归一化为单位范数（零列保持0），消除参数尺度对秩的影响
    column_norm = np.linalg.norm(whitened, axis=0)
    scaled = np.zeros_like(whitened)
    nonzero = column_norm > np.finfo(np.float64).tiny
    scaled[:, nonzero] = whitened[:, nonzero] / column_norm[nonzero]

    # 即使 Hermitian 数据度量为复数，参数本身仍是实数。
    # 参数是实数；即使白化度量/数据协方差为复 Hermitian，也将实部与虚部上下堆叠判秩
    rank_matrix = np.vstack((scaled.real, scaled.imag))
    # SVD 奇异值按 max(shape)*sqrt(eps) 相关阈值截断计数
    singular_values = np.linalg.svd(rank_matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0
    tolerance = (
        singular_values[0]
        * max(rank_matrix.shape)
        * JACOBIAN_RANK_RTOL
    )
    # 数值秩 = 严格大于容差阈值的奇异值个数
    return int(np.count_nonzero(singular_values > tolerance))


def _numerical_model_jacobian_rank(
    model: Callable,
    x_coor,
    parameters: dict,
    param_names: List[str],
    cov: np.ndarray,
    svdcut: Union[float, str, None],
    n_data: int,
    metric: Optional[_JacobianMetric] = None,
) -> int:
    """以有限差分构造完整数值模型 Jacobian 并返回其白化秩（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``。
    x_coor
        模型自变量。
    parameters : dict
        当前参数值（每个参数需为实标量）。
    param_names : list[str]
        参数名顺序（决定 Jacobian 列顺序）。
    cov : np.ndarray
        协方差矩阵。
    svdcut : float | str | None
        SVD 调节参数。
    n_data : int
        数据点数。
    metric : _JacobianMetric | None, default None
        预计算白化度量。

    Returns
    -------
    int
        白化后的数值秩；``param_names`` 为空时返回 0。

    Raises
    ------
    ValueError
        任一参数列估计失败（驻点以外不确定/折点等，见
        ``_finite_difference_column``）、模型输出形状/有限性不满足、或导数
        非有限（``_require_finite_array`` 消息 ``model Jacobian``）。
    np.linalg.LinAlgError
        度量分母非正。

    Notes
    -----
    1. 先计算一次 ``base_output = _evaluate_finite_model(...)`` 供所有列
       复用，避免每列重复基准求值。
    2. 对每个参数名调用 ``_finite_difference_column(..., base_output)``，
       再 ``_require_finite_array("model Jacobian", derivative)``；按列
       ``np.column_stack`` 拼成 ``(Ndata,Nparam)``。
    3. 调用 ``_jacobian_matrix_rank`` 完成白化与秩计算。参数始终按实数
       扰动；注释指出对称 ``b^3`` 在 ``b=0`` 附近以 ``h^2`` 消失的“气泡”
       残差不会被提升为可辨识切向；驻点列判零而非误判为独立参数。
    4. ``metric`` 可选以保留旧调用签名；``fit`` 会传入预计算度量避免每个
       样本重复特征分解。
    """
    columns = []
    base_output = _evaluate_finite_model(model, x_coor, parameters, n_data)
    for name in param_names:
        # 基准输出 base_output 只算一次供所有参数列复用；每列再用多尺度差分独立估计
        derivative = _finite_difference_column(
            model, x_coor, parameters, name, n_data, base_output)
        columns.append(_require_finite_array("model Jacobian", derivative))

    if not columns:
        return 0
    # 按参数顺序拼列得到 (Ndata, Nparam) Jacobian，再交白化度量求秩
    jacobian = np.column_stack(columns)
    return _jacobian_matrix_rank(
        jacobian, cov, svdcut, metric=metric)


def _model_jacobian_rank(
    model: Callable,
    x_coor,
    parameters: dict,
    param_names: List[str],
    cov: np.ndarray,
    svdcut: Union[float, str, None],
    n_data: int,
    jacobian: Optional[Callable] = None,
    metric: Optional[_JacobianMetric] = None,
) -> int:
    """从解析 Jacobian 或保守数值差分返回局部模型秩（内部辅助）。

    Parameters
    ----------
    model : callable
        模型 ``model(x_coor, parameters)``；无论是否提供解析 Jacobian，都会
        先调用 ``model(x_coor, parameters)`` 校验模型输出。
    x_coor
        模型自变量。
    parameters : dict
        当前参数值；参数名必须对应实标量。
    param_names : list[str]
        参数名有序列表。
    cov : np.ndarray
        协方差矩阵。
    svdcut : float | str | None
        SVD 调节参数。
    n_data : int
        观测点数。
    jacobian : callable | None, default None
        可选解析 Jacobian ``jacobian(x_coor, parameters)``：返回
        ``{name: (Ndata,)}``（键集合须等于 ``set(param_names)``）或
        ``(Ndata, Nparam)`` 数组（列顺序同 ``param_names``）。
    metric : _JacobianMetric | None, default None
        预计算白化度量。

    Returns
    -------
    int
        白化度量下模型 Jacobian 的数值秩。

    Raises
    ------
    ValueError
        * 无解析 Jacobian：透传 ``_numerical_model_jacobian_rank`` 的异常；
        * 解析映射键集合不等于参数名集合：
          ``analytic model Jacobian mapping keys must match fit
          parameters``；
        * 映射某列非有限：``analytic model Jacobian column {name} must
          contain only finite ...``（来自 ``_require_finite_array``）；
        * 映射列 shape 不是 ``(n_data,)``：
          ``analytic model Jacobian mapping columns must each have shape
          ({n_data},)``；
        * 非映射返回非有限：
          ``analytic model Jacobian must contain only finite ...``；
        * 矩阵 shape 不是 ``(n_data, len(param_names))``：
          ``analytic model Jacobian shape must be {expected_shape}, got
          {matrix.shape}``；
        * 参数非实标量（``_real_parameter_scalar``）或模型输出违约
          （``_evaluate_finite_model``）。
    np.linalg.LinAlgError
        度量分母非正。

    Notes
    -----
    * 解析分支先做 ``_evaluate_finite_model`` 并逐个参数
      ``_real_parameter_scalar`` 校验；映射分支按 ``param_names`` 顺序取列，
      不依赖字典插入顺序。
    * 无解析分支直接委托数值差分；注释强调黑盒无有限响应时报告为
      “numerically indeterminate”而非静默当零列。
    * 校验后的矩阵统一交 ``_jacobian_matrix_rank`` 做白化列归一化与秩；
      ``metric`` 由 ``fit``/``fit_central`` 传入以复用协方差本征系统。
    """
    # 未提供解析 Jacobian 时退回保守的多尺度有限差分秩（可能拒绝黑盒零列）
    if jacobian is None:
        return _numerical_model_jacobian_rank(
            model,
            x_coor,
            parameters,
            param_names,
            cov,
            svdcut,
            n_data,
            metric=metric,
        )

    _evaluate_finite_model(model, x_coor, parameters, n_data)
    for name in param_names:
        _real_parameter_scalar(parameters, name)
    # 解析 Jacobian 支持 {参数名: 列} 映射或 (Ndata,Nparam) 矩阵两种返回形式
    raw_jacobian = jacobian(x_coor, parameters)
    # 映射形式要求键集合与参数名严格相等；按 param_names 顺序取列避免字典序依赖
    if isinstance(raw_jacobian, Mapping):
        if set(raw_jacobian) != set(param_names):
            raise ValueError(
                "analytic model Jacobian mapping keys must match fit parameters"
            )
        columns = []
        for name in param_names:
            column = _require_finite_array(
                f"analytic model Jacobian column {name}",
                raw_jacobian[name],
            )
            if column.shape != (n_data,):
                raise ValueError(
                    "analytic model Jacobian mapping columns must each have "
                    f"shape ({n_data},)"
                )
            columns.append(column)
        matrix = np.column_stack(columns)
    else:
        matrix = _require_finite_array(
            "analytic model Jacobian", raw_jacobian)
    # 矩阵形式必须严格满足 (Ndata, Nparam) 形状；列顺序视为与 param_names 一致
    expected_shape = (n_data, len(param_names))
    if matrix.shape != expected_shape:
        raise ValueError(
            "analytic model Jacobian shape must be "
            f"{expected_shape}, got {matrix.shape}"
        )
    return _jacobian_matrix_rank(
    # 解析 Jacobian 与数值路径共用同一白化秩算法
        matrix, cov, svdcut, metric=metric)


def fit(
    y_coor: np.ndarray,
    x_coor,
    model: Callable,
    fitpa: FitParams,
    jackknife: bool = False,
    debug: bool = False,
    debugNfit: Optional[int] = 20,
):
    """对每个重采样样本做 lsqfit 非线性拟合并返回逐样本参数与诊断信息。

    Parameters
    ----------
    y_coor : np.ndarray, shape (Nsample, Ndata)
        观测数据矩阵（样本轴 0、数据点轴 1）；必须为二维、实数、有限，
        且至少一个样本。复数观测请显式堆叠实/虚分量并配匹配协方差。
    x_coor
        拟合点自变量（列表/数组，如网格点或 ``[(dt,dtau),...]``）；仅要求
        可被 ``np.asarray`` 且有限（由 ``_require_finite_array("x_coor",
        x_coor)`` 检查），随后原样传给模型与 lsqfit。
    model : callable
        模型 ``model(x_coor, parameters) -> np.ndarray``，必须返回形状
        ``(Ndata,)`` 的有限数值向量。
    fitpa : FitParams
        拟合配置：``p0``（参数名/初值，键顺序即输出顺序与列顺序）、可空
        ``prior``（键集合须与 ``p0`` 相同，非空时优先使用）、``svdcut``、
        可选解析 ``jacobian``。``dt_start/dt_end/nex`` 由上层使用，本函数
        不读取。
    jackknife : bool, default False
        传给 ``cov_mat(y_coor, jackknife=jackknife)``：True 用 delete-one
        jackknife 公式，False 用普通协方差分母（见 ``_disconnected.cov_mat``）。
    debug : bool, default False
        调试模式：只拟合前 ``min(debugNfit, Nsample)`` 个样本；协方差仍由
        全部样本计算；未拟合样本的结果保持 NaN；输出数组长度恒为
        ``Nsample``。
    debugNfit : int | None, default 20
        调试模式实际拟合的最大样本数；仅在 ``debug=True`` 时参与
        ``min(debugNfit, Nsample)``；``None`` 或非整数会导致 ``min`` 抛错。

    Returns
    -------
    tuple[dict, np.ndarray, float, object | None]
        ``(fit_result, cov, cond, last_fit_info)``：
        * ``fit_result``：字典，键为 ``p0`` 全部参数名与保留键 ``"chi2"``，
          每个值为形状 ``(Nsample,)`` 的数组；成功样本填入参数估计与
          ``chi2/dof``（``_fit.chi2 / _fit.dof``），失败/跳过/未拟合样本保持
          NaN；
        * ``cov``：``cov_mat(y_coor, jackknife=...)`` 返回的协方差矩阵；
        * ``cond``：``cov_mat`` 返回的条件数；
        * ``last_fit_info``：最后一个成功通过拟合与门控的 lsqfit 结果对象
          （附 ``pyqcd_fit_status`` 与 ``pyqcd_data_identifiable``）；若无任何
          可辨识解或拟合未进入循环则为 ``None``。

    Raises
    ------
    ValueError
        * ``y_coor`` 非二维 / 无样本 / 含非有限值 / 为复数；
        * ``x_coor`` 非有限数值；
        * prior 非空但键集合与 ``p0`` 不一致；
        * 初值模型输出或样本拟合模型输出 shape/类型/有限性违约；
        * 总可辨识门：无数据自由度、prior 键不符等（具体由
          ``fit_identifiability`` 返回并在检查失败时返回而非抛错；但 prior
          键集合不符在调用前抛 ``ValueError``）；
        * ``svdcut=None`` 且样本秩小于 ``Ndata``；
        * lsqfit 参数均值非有限/非标量、残差非有限、``dof<=0``、
          ``chi2/dof`` 非有限；
        * 解析 Jacobian 键/形状/有限性违约（来自 ``_model_jacobian_rank``）。
    np.linalg.LinAlgError
        白化度量分母非正（来自 ``_prepare_jacobian_metric``）。
    其他异常
        ``cov_mat``、``lsqfit.nonlinear_fit`` 与 ``model`` 自身抛出的异常
        原样传播。

    Notes
    -----
    1. **总体流程**：
       * 校验 ``y_coor``（二维/非空/有限/实）与 ``x_coor`` 有限性；
       * ``use_prior = prior 非空``；校验 prior 键集合等于 ``p0`` 键集合；
       * 以 ``p0`` 调用 ``_evaluate_finite_model`` 预检模型输出形状；
       * 计算 ``Nfit = min(debugNfit, Nsample) if debug else Nsample``；
       * 初始化结果 NaN 矩阵（含 ``"chi2"``）；
       * 协方差只算一次：``cov, cond = cov_mat(y_coor, jackknife=...)``；
         解析 ``svdcut``；由相关矩阵本征系统计算有效秩/样本秩；调用
         ``fit_identifiability(Ndata, n_params, effective_rank,
         sample_rank=sample_rank, has_prior=use_prior)``。不通过时立即返回
         ``(全 NaN结果, cov, cond, None)``；
       * 若 ``resolved_svdcut is None`` 且 ``sample_rank < Ndata``：抛
         ``ValueError``（提示用 auto 或显式非零 cut）；
       * 构造一次 ``jacobian_metric = _prepare_jacobian_metric(...)``，供所有
         样本复用。
    2. **逐样本循环**（``_id ∈ [0,Nfit)``）：
       * ``y_gvar = gv.gvar(y_coor[_id], cov)``（每个样本同一协方差）；
         prior 非空时 ``lsqfit.nonlinear_fit(data=(x_coor,y_gvar),
         prior=..., fcn=model, svdcut=resolved_svdcut)``，否则传
         ``p0=fitpa.p0``；
       * 提取 ``_fit.pmean[name]`` 并校验为有限标量（shape 元素数 1），组成
         ``parameter_values``；
       * 用这些参数重算模型并校验形状/有限性，按 ``y_coor[_id].reshape(-1) -
         fitted`` 求残差并校验有限；
       * **无 prior**：调用 ``_model_jacobian_rank``（解析或数值）得
         ``model_rank``；若 ``model_rank < n_params`` 则 ``continue``（该样本
         保持 NaN，不更新 last_fit_info）；通过则附加
         ``_fit.pyqcd_fit_status = "identifiable"`` 与
         ``_fit.pyqcd_data_identifiable = True``；
       * **有 prior**：跳过 Jacobian 秩门，附加
         ``_fit.pyqcd_fit_status = "prior_constrained"``、``_fit.pyqcd_data_identifiable = None``；
       * 读取 ``_fit.dof``（必须有限且 ``>0``），计算
         ``chi2_dof = _fit.chi2 / dof`` 并校验有限；将参数与 chi2 写入结果，
         更新 ``last_fit_info = _fit``。
    3. **状态契约**：lsqfit 对象上的两个附加属性被下游
       ``_disconnected.fit_status_from_samples`` 消费；不改变既有四元返回
       解包方式。prior 分支允许参数数多于一/秩不足但明确不宣称数据可辨识。
    4. **debug 行为**：只填前 Nfit 个样本，其余为 NaN；``last_fit_info``
       仍只指向循环中最后成功样本。
    5. **注意**： ``fit_result`` 的保留键 ``"chi2"`` 存的是 ``chi2/dof``
       （``_fit.chi2/_fit.dof``），不是原始卡方；调试/输出打印中常标为
       ``chi2/dof``。
    """
    import gvar as gv
    import lsqfit

    # 观测矩阵契约：必须二维 (Nsample,Ndata)、非空、有限、实数；复数需外部拆分实/虚部
    y_coor = np.asarray(y_coor)
    # 样本轴 0、数据点轴 1；debug 只影响拟合样本数，不改变协方差来源
    if y_coor.ndim != 2:
        raise ValueError("y_coor must be a two-dimensional sample matrix")
    Nsample, Ndata = y_coor.shape
    if Nsample == 0:
        raise ValueError("y_coor must contain at least one sample")
    y_coor = _require_finite_array("y_coor", y_coor)
    # 明确拒绝复数观测；提示显式堆叠实/虚分量并配匹配协方差
    if np.iscomplexobj(y_coor):
        raise ValueError(
            "complex y_coor is not supported; explicitly stack real/imag "
            "components with a matching covariance"
        )
    _require_finite_array("x_coor", x_coor)

    use_prior = fitpa.prior is not None and len(fitpa.prior) > 0
    param_names = list(fitpa.p0.keys())
    # prior 非空时键集合必须与 p0 完全一致，否则无法把先验映射到参数
    if use_prior and set(fitpa.prior.keys()) != set(param_names):
        raise ValueError("prior and p0 must have the same parameter keys")
    n_params = len(param_names)
    # 用初值预检模型输出形状/有限性，避免在样本循环中才发现模型契约错误
    _evaluate_finite_model(model, x_coor, fitpa.p0, Ndata)

    # debug 模式仅拟合前 Nfit 个样本，其余保持 NaN；输出数组长度仍是 Nsample
    Nfit = min(debugNfit, Nsample) if debug else Nsample

    fit_result = {name: np.full(Nsample, np.nan) for name in param_names}
    fit_result["chi2"] = np.full(Nsample, np.nan)

    # 协方差由全部 Nsample 样本一次计算（与 debug 无关）；随后做总可辨识性门
    cov, cond = cov_mat(y_coor, jackknife=jackknife)
    resolved_svdcut = _validate_svdcut(fitpa.svdcut)
    covariance_eigensystem = _correlation_eigensystem(cov)
    effective_rank = _covariance_effective_rank_from_eigensystem(
        covariance_eigensystem, resolved_svdcut)
    sample_rank = _covariance_sample_rank_from_eigensystem(
        covariance_eigensystem)
    # 总可辨识性门：无自由度/秩不足时返回全 NaN 结果与 None last_fit（不进入 lsqfit）
    identifiable, _ = fit_identifiability(
        y_coor.shape[1], n_params, effective_rank,
        sample_rank=sample_rank, has_prior=use_prior)
    if not identifiable:
        # 返回协方差与条件数供调用方诊断，但所有样本结果保持 NaN
        return fit_result, cov, cond, None
    # svdcut=None 严格不调节：奇异协方差直接报错，避免静默病态求解
    if resolved_svdcut is None and sample_rank < y_coor.shape[1]:
        raise ValueError(
            "svdcut=None disables SVD regulation but encountered a singular covariance; "
            "use svdcut='auto' or an explicit nonzero cut")
    # 预计算白化度量，供每个样本的模型 Jacobian 秩检查共享（避免重复 eigh）
    jacobian_metric = _prepare_jacobian_metric(
        covariance_eigensystem, resolved_svdcut)

    # 记录最后一个通过所有门的 lsqfit 结果；全失败时为 None
    last_fit_info = None
    # 逐样本拟合循环：每个样本独立构造 gvar(y_i, cov) 并调用 lsqfit
    for _id in range(Nfit):
        # 该样本点使用全体样本协方差；prior 优先于 p0
        y_gvar = gv.gvar(y_coor[_id], cov)
        # 有 prior：不传 p0，lsqfit 以 prior 为起点/约束；后续跳过模型 Jacobian 秩门
        if use_prior:
            _fit = lsqfit.nonlinear_fit(
                data=(x_coor, y_gvar), prior=fitpa.prior,
                fcn=model, svdcut=resolved_svdcut)
        else:
            _fit = lsqfit.nonlinear_fit(
                data=(x_coor, y_gvar), p0=fitpa.p0,
                fcn=model, svdcut=resolved_svdcut)

        # 提取 lsqfit 参数均值并逐个校验为有限标量，组成模型重算用字典
        parameter_values = {}
        for name in param_names:
            value = _require_finite_array(
                f"fit parameter {name}", _fit.pmean[name])
            if value.size != 1:
                raise ValueError(f"fit parameter {name} must be a scalar")
            parameter_values[name] = value.reshape(-1)[0]

        fitted = _evaluate_finite_model(
            model, x_coor, parameter_values, Ndata)
            # 重算模型并与当前样本作差；残差必须有限（非有限说明拟合/模型数值异常）
        with np.errstate(invalid="ignore", over="ignore"):
            residual = y_coor[_id].reshape(-1) - fitted
        _require_finite_array("fit residual", residual)

        # 无 prior 时在拟合点评估模型 Jacobian 的白化秩；秩不足样本保持 NaN 并跳过
        if not use_prior:
            model_rank = _model_jacobian_rank(
                model,
                x_coor,
                parameter_values,
                param_names,
                cov,
                resolved_svdcut,
                Ndata,
                jacobian=fitpa.jacobian,
                metric=jacobian_metric,
            )
                # Jacobian 列秩不足以支撑 n_params 个独立参数：不信任该样本拟合值
            if model_rank < n_params:
                continue
            # 给 lsqfit 对象附加状态标记，供 fit_status_from_samples 消费
            _fit.pyqcd_fit_status = "identifiable"
            _fit.pyqcd_data_identifiable = True
        else:
            _fit.pyqcd_fit_status = "prior_constrained"
            _fit.pyqcd_data_identifiable = None

        # 读取 lsqfit 的 dof 并要求正有限；保存参数均值与 chi2/dof（非原始 chi2）
        dof = _require_finite_array("fit dof", _fit.dof).reshape(-1)[0]
        if dof <= 0:
            raise ValueError("fit dof must be positive")
        chi2_dof = _fit.chi2 / dof
        _require_finite_array("fit chi2/dof", chi2_dof)

        for name in param_names:
            # 仅成功样本写入结果；失败/跳过样本维持 NaN
            fit_result[name][_id] = parameter_values[name]
        fit_result["chi2"][_id] = chi2_dof
        last_fit_info = _fit

    # 四元返回保持既有解包契约；状态附加在 last_fit_info 上
    return fit_result, cov, cond, last_fit_info


def fit_central(y_coor, x_coor, model, fitpa: FitParams, cov,
                jackknife: bool = False):
    """用原始全样本数据做一次中心拟合（非重采样复制品拟合）。

    Parameters
    ----------
    y_coor : array-like, shape (Ndata,)
        原始全样本观测值（可被压平成一维；必须实数、有限；长度等于
        ``cov`` 维度）。
    x_coor
        拟合点自变量；只要求可被转数组（不强制数值有限？实际
        ``_require_finite_array`` 检查有限数值），原样传给模型/lsqfit。
    model : callable
        模型 ``model(x_coor, parameters) -> (Ndata,)``。
    fitpa : FitParams
        拟合配置；``p0``、可选 ``prior``、``svdcut``、可选解析
        ``jacobian``。
    cov : np.ndarray, shape (Ndata, Ndata)
        原始全样本的协方差矩阵（通常来自重采样协方差构造；本函数不重新
        计算）。
    jackknife : bool, default False
        仅写入返回的 ``metadata["jackknife_covariance"]`` 作为协方差来源
        标记，其余不改变计算。

    Returns
    -------
    tuple[object | None, str, str, dict]
        ``(fit_info, status, reason, metadata)``：
        * **总可辨识门失败**：``fit_info=None``，``status="statistically_unidentifiable"``，
          ``reason`` 为 ``fit_identifiability`` 的 gate_reason；
        * **中心模型 Jacobian 秩不足**（无 prior 时）：
          ``fit_info=None``，``status="statistically_unidentifiable"``，
          ``reason=f"central model Jacobian rank={model_rank} < Nparam={n_params}"``；
        * **成功**：``fit_info`` 为 lsqfit 结果对象（已附加
          ``pyqcd_fit_status`` 与 ``pyqcd_data_identifiable``）；``status`` 为
          ``"identifiable"``（无 prior 且秩通过）或 ``"prior_constrained"``
          （有 prior）；``reason`` 成功时恒返回字面量 ``"identifiable"``；
        * ``metadata`` 字典：
          - 所有路径共有：``n_data``、``n_param``、``effective_rank``、
            ``sample_rank``、``svdcut``（解析后）、``jackknife_covariance``；
          - 进入 lsqfit 且残差计算后追加：``residual_rms``
            （``sqrt(mean(residual**2))``）；
          - 无 prior 且进入秩检查后追加：``model_rank``；
          - 成功路径追加：``parameter``（参数名→float 字典）、``chi2``、
            ``dof``、``chi2_dof``。

    Raises
    ------
    ValueError
        * ``cov`` shape 不等于 ``(len(y), len(y))``：
          ``central covariance shape must be {expected}, got {cov.shape}``；
        * ``y`` 为复数：``central fit requires an explicitly real
          observable``；
        * 模型初值/拟合点输出违约或参数非有限；
        * prior 非空但键集合与 ``p0`` 不一致；
        * ``svdcut=None`` 且 ``sample_rank < len(y)``：
          ``svdcut=None cannot be used with a singular central covariance``；
        * 中心 dof ``<=0``：``central fit dof must be positive``；
        * 解析 Jacobian 校验失败（来自 ``_model_jacobian_rank``）。
    np.linalg.LinAlgError
        白化度量分母非正（当无 prior 且进入模型秩检查时）。
    其他异常
        ``_correlation_eigensystem``、``lsqfit.nonlinear_fit``、模型异常等
        向上传播。

    Notes
    -----
    1. 输入处理：``y = _require_finite_array("central y_coor",
       y_coor).reshape(-1)``；``cov = np.asarray(cov)`` 后检查形状；拒绝
       复数 ``y``；``param_names = list(fitpa.p0.keys())``；先以
       ``p0`` 校验模型输出长度 ``y.size``。
    2. 协方差本征系统与门控：
       ``resolved_svdcut = _validate_svdcut(fitpa.svdcut)``；
       ``eigensystem = _correlation_eigensystem(cov)``；有效秩/样本秩按
       已算 eigensystem 计算；``use_prior`` 非空时再次校验 prior 键集合；
       ``identifiable, gate_reason = fit_identifiability(y.size, n_params,
       effective_rank, sample_rank=sample_rank, has_prior=use_prior)``；
       若失败直接返回，metadata 只有基础六个字段。
    3. 构造 ``metadata`` 后，若 ``resolved_svdcut is None and sample_rank <
       y.size`` 抛 ``ValueError``。
    4. 拟合：``y_gvar = gv.gvar(y, cov)``；prior 分支传 prior，否则传 p0；
       不向 `lsqfit` 传 ``jackknife``（协方差已给定）。
       参数以 ``float(_require_finite_array(...).reshape(-1)[0])`` 取出并
       存为 Python float；随后模型重算与残差有限性检查，记录
       ``residual_rms``。
    5. 无 prior 时：``metric = _prepare_jacobian_metric(eigensystem,
       resolved_svdcut)``；调用 ``_model_jacobian_rank(..., jacobian=
       fitpa.jacobian, metric=metric)``；写入 ``metadata["model_rank"]``；
       若 ``model_rank < n_params`` 返回 None 与原因（此时 metadata 无
       ``parameter/chi2/dof/chi2_dof``）；否则给 info 附加
       ``pyqcd_fit_status="identifiable"``、``pyqcd_data_identifiable=True``。
       有 prior 时附加 ``"prior_constrained"`` 与
       ``pyqcd_data_identifiable=None``。
    6. 最后读取 ``info.dof``（转 float 并校验有限/正），
       ``metadata.update({"parameter": parameters, "chi2": float(info.chi2),
       "dof": dof, "chi2_dof": float(info.chi2/dof)})``；返回
       ``(info, status, "identifiable", metadata)``。
    7. 与 ``fit`` 的区别：``fit`` 对每个重采样样本重复拟合并以样本分布
       估计误差；``fit_central`` 对原始全样本仅拟一次，用于中心值与
       ``residual_rms``/状态报告，不替代重采样误差。
    """
    import gvar as gv
    import lsqfit

    # 中心拟合针对原始全样本向量 y，先展平并校验有限；协方差形状必须匹配
    y = _require_finite_array("central y_coor", y_coor).reshape(-1)
    x = _require_finite_array("central x_coor", x_coor)
    cov = np.asarray(cov)
    expected_shape = (y.size, y.size)
    # cov 必须为 (Ndata,Ndata)；中心观测必须为实数（复数需外部处理）
    if cov.shape != expected_shape:
        raise ValueError(
            f"central covariance shape must be {expected_shape}, got {cov.shape}")
    # 与 fit 一致：中心拟合仅接受显式实可观测量
    if np.iscomplexobj(y):
        raise ValueError("central fit requires an explicitly real observable")
    param_names = list(fitpa.p0.keys())
    n_params = len(param_names)
    _evaluate_finite_model(model, x, fitpa.p0, y.size)
    resolved_svdcut = _validate_svdcut(fitpa.svdcut)
    eigensystem = _correlation_eigensystem(cov)
    effective_rank = _covariance_effective_rank_from_eigensystem(
        eigensystem, resolved_svdcut)
    sample_rank = _covariance_sample_rank_from_eigensystem(eigensystem)
    use_prior = fitpa.prior is not None and len(fitpa.prior) > 0
    # prior 非空且键集合必须与 p0 参数名一致
    if use_prior and set(fitpa.prior) != set(param_names):
        raise ValueError("prior and p0 must have the same parameter keys")
    identifiable, gate_reason = fit_identifiability(
        y.size, n_params, effective_rank, sample_rank=sample_rank,
        has_prior=use_prior)
    # 记录基础元数据（样本/参数数、有效秩/样本秩、解析后 svdcut、协方差来源标记）
    metadata = {
        "n_data": int(y.size),
        "n_param": int(n_params),
        "effective_rank": int(effective_rank),
        "sample_rank": int(sample_rank),
        "svdcut": resolved_svdcut,
        "jackknife_covariance": bool(jackknife),
    }
    if not identifiable:
        # 总门失败：不执行 lsqfit，返回失败状态、原因与基础元数据
        return None, "statistically_unidentifiable", gate_reason, metadata
    # svdcut=None 不允许奇异中心协方差；与 fit 中同类保护一致
    if resolved_svdcut is None and sample_rank < y.size:
        raise ValueError(
            "svdcut=None cannot be used with a singular central covariance")

    # 以完整 y 与给定协方差构造 gvar 并做一次中心 lsqfit（prior 优先）
    y_gvar = gv.gvar(y, cov)
    if use_prior:
        info = lsqfit.nonlinear_fit(
            data=(x, y_gvar), prior=fitpa.prior, fcn=model,
            svdcut=resolved_svdcut)
    else:
        info = lsqfit.nonlinear_fit(
            data=(x, y_gvar), p0=fitpa.p0, fcn=model,
            svdcut=resolved_svdcut)
    # 提取参数均值并强制转 Python float（同时校验有限标量形状）
    parameters = {
        name: float(_require_finite_array(
            f"central fit parameter {name}", info.pmean[name]).reshape(-1)[0])
        for name in param_names
    }
    fitted = _evaluate_finite_model(model, x, parameters, y.size)
    residual = _require_finite_array("central fit residual", y - fitted)
    metadata["residual_rms"] = float(np.sqrt(np.mean(residual ** 2)))
    if not use_prior:
        # 无 prior 时在中心拟合点做模型 Jacobian 白化秩检查（解析或数值）
        metric = _prepare_jacobian_metric(eigensystem, resolved_svdcut)
        model_rank = _model_jacobian_rank(
            model, x, parameters, param_names, cov, resolved_svdcut,
            y.size, jacobian=fitpa.jacobian, metric=metric)
        # 记录模型秩；秩不足返回 None 与原因，不返回拟合对象
        metadata["model_rank"] = int(model_rank)
        if model_rank < n_params:
        # 中心点模型 Jacobian 列秩不足：视为统计不可辨识，保留 metadata 供诊断
            return (
                None, "statistically_unidentifiable",
                f"central model Jacobian rank={model_rank} < Nparam={n_params}",
                metadata,
            )
        # 通过中心秩检查：附加可辨识状态到 lsqfit 对象
        info.pyqcd_fit_status = "identifiable"
        info.pyqcd_data_identifiable = True
        status = "identifiable"
    else:
        # prior 分支：附加 prior_constrained 标记，且 data_identifiable 置 None
        info.pyqcd_fit_status = "prior_constrained"
        info.pyqcd_data_identifiable = None
        status = "prior_constrained"
    # 校验中心 dof>0，再补充参数/卡方/dof/chi2_dof 到元数据
    dof = float(_require_finite_array("central fit dof", info.dof).reshape(-1)[0])
    if dof <= 0:
        raise ValueError("central fit dof must be positive")
    # 成功路径元数据包含拟合参数、chi2、dof 与 chi2/dof
    metadata.update({
        "parameter": parameters,
        "chi2": float(info.chi2),
        "dof": dof,
        "chi2_dof": float(info.chi2 / dof),
    })
    # 成功返回：reason 恒为 identifiable；调用方应以 status 区分 prior_constrained
    return info, status, "identifiable", metadata


def make_summary_table(field_names: List[str], rows: List[List[str]],
                       align: Optional[Dict[str, str]] = None) -> str:
    """生成 PrettyTable 风格的纯 ASCII 对齐表格（无外部依赖）。

    Parameters
    ----------
    field_names : list[str]
        列名列表（长度即列数）。
    rows : list[list]
        每行各列值；实现会先对每个 ``r[i]``（``i=0..n_cols-1``）取
        ``len(str(...))`` 参与列宽计算，因此每行至少需有 ``n_cols`` 个
        元素（否则索引抛错）；超出列数的元素在格式化时被 ``zip`` 截断忽略。
    align : dict[str, str] | None, default None
        列名到对齐方式 ``'l'``（左）/``'r'``（右）的映射；未提供或其它值
        按居中（``str.center``）处理。表头始终居中。

    Returns
    -------
    str
        多行字符串（``\n`` 连接、末尾无换行）：顶部/表头/表头下边框/
        数据行/底部边框。边框由 ``+`` 与 ``-`` 拼出，每个单元格两侧留一空格。

    Raises
    ------
    IndexError
        某行元素数少于 ``field_names`` 时在列宽计算阶段抛出；字段名/行值
        不可 ``str()`` 时由 Python 抛出（本函数假定可字符串化）。
    TypeError/AttributeError
        参数类型不符合（如 rows 非列表）时自然抛出。

    Notes
    -----
    1. 列宽 ``colw[i] = max(len(str(field)), max_r len(str(r[i])))``，
       宽度按字符数而非东亚显示宽度计算（中文字符宽度按 1 计，可能显示
       错位）。
    2. 内部辅助 ``_fmt(cell, w, a)``：``a=='l'`` 用 ``ljust``、``a=='r'``
       用 ``rjust``，其余用 ``center``。
    3. 数据行按 ``zip(r, colw)`` 生成单元格，``align.get(field_names[i],
       "c")`` 逐列取对齐；表格不自动换行。上层工作流用它生成 ``Summary
       Table`` 报告段。
    """
    # 列宽：先取表头字符长度，再逐行逐列取单元格 str 长度的最大值
    n_cols = len(field_names)
    colw = [len(str(f)) for f in field_names]
    for r in rows:
        for i in range(n_cols):
            colw[i] = max(colw[i], len(str(r[i])))

    def _fmt(cell, w, a):
        """将单元格字符串按列宽与对齐方式格式化（``make_summary_table`` 内嵌辅助）。

        Parameters
        ----------
        cell : object
            单元格值，先 ``str(cell)``。
        w : int
            列宽（字符数）。
        a : str
            对齐方式：``"l"`` 左对齐、``"r"`` 右对齐，其余（含 ``"c"``/未知）
            居中。

        Returns
        -------
        str
            恰好以空格补齐到宽度 ``w`` 的字符串（若原串更长则原样超出宽度，
            不截断）。
        """
        cell = str(cell)
        if a == "l":
            return cell.ljust(w)
        if a == "r":
            return cell.rjust(w)
        return cell.center(w)

    # 对齐表默认为空（全部居中）；表头固定居中
    align = align or {}
    # 构造 +---+ 边框与 | 单元格 | 表头行；列宽按字符数（未考虑双宽字符）
    border = "+" + "+".join("-" * (w + 2) for w in colw) + "+"
    head = "|" + "|".join(" " + _fmt(f, w, "c") + " "
                          for f, w in zip(field_names, colw)) + "|"
    lines = [border, head, border]
    for r in rows:
        # 逐行生成数据行，每列按 align.get(列名, 'c') 对齐；超长单元格不截断
        line = "|" + "|".join(" " + _fmt(v, w, align.get(field_names[i], "c")) + " "
                              for i, (v, w) in enumerate(zip(r, colw))) + "|"
        lines.append(line)
    lines.append(border)
    return "\n".join(lines)


def fit_report_lines(title: str, header: Dict[str, object], sep: str = "=" * 72) -> List[str]:
    """构造通用拟合报告头部行列表。

    Parameters
    ----------
    title : str
        报告标题；输出为 ``f"  {title}"``（两空格缩进）。
    header : dict[str, object]
        头部键值对，按插入顺序逐行输出为
        ``f"  {k:14s}: {v}"``（键左对齐最小宽度 14，超长不截断）。
    sep : str, default ``"="*72``
        分隔线字符串，用于上下两条横向分隔。

    Returns
    -------
    list[str]
        行列表：``[sep, "  "+title, sep, *header_lines, sep, ""]``；
        末尾固定包含一个空字符串行，便于上层直接 ``extend``/追加后续段落。

    Notes
    -----
    1. 不写文件；调用方（如 ``_ratio2pt.do_fit_and_report``、
       ``_proton_energy.do_fit``、``_fh.do_fit_and_report``）负责把返回列表
       与后续行拼接并写出报告。
    2. 若上层需在头部插入聚合状态行，会对返回列表做 ``insert``（例如索引
       5/6 位于 header 与分隔线之后、末尾空行前后，具体取决于 header 项数；
       上层按自身约定处理）。
    3. header 为空时仍返回 5 行（两条分隔、标题、分隔、空行）。
    """
    # 报告头版式：分隔线 / 两空格缩进标题 / 分隔线 / header 键值 / 分隔线 / 空行
    lines = [sep, f"  {title}", sep]
    # 键左对齐最小宽度14；header 保持插入顺序，超长键不截断
    for k, v in header.items():
        lines.append(f"  {k:14s}: {v}")
    lines.append(sep)
    # 末尾保留空行，方便上层追加逐样本/逐 z 明细与 Summary Table
    lines.append("")
    return lines
