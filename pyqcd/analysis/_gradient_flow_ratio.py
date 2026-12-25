"""
参考 schema-v2 梯度流胶子 disconnected C3/C2 统计。

输入 OPE 的轴为
``(configuration, channel, z_orientation, component, z, t)``；
输入两点函数的轴为
``(channel, direction, configuration, tsep, t_source, momentum)``。

统计层保留完整复数。特别是 helicity 通道使用完整 `pol35` 两点函数
构造 covariance；只有在显示或物理相位投影阶段才取
``Re[-i R_H] = Im(R_H)``。

有限横距通过 ``calculate_gradient_flow_tmd_ratios`` 暴露显式 ``b`` 轴；
该包装层复用同一复数 ratio-v2 核心，不引入第二套估计量。

模块定位
--------
``pyqcd/analysis/_gradient_flow_ratio.py`` 是**梯度流胶子 disconnected
C3/C2 统计与 schema 校验核心**（schema-v2 / TMD b 扩展 v2 / 2D 横距 v3）。
它把原始 OPE 与两点函数在组态/source 上做 ensemble 协方差扣除、逐通道/
方向/z/插入时间计算复数 ratio、delete-one jackknife 误差/偏差修正、
helical 相位投影，并对结果数组提供一套严格的轴/dtype/恒等式/元数据
校验器。该模块不读取文件、不绘图、不 import ``refer/`` 或
``pyqcd.testing``；由 ``pyqcd/testing/tmd/analyze_full_production.py``、
``pyqcd/testing/tmd/cross_reference_donghx.py`` 及契约
``_gradient_flow_gluon_contract.py`` 等调用，OPE 的通道/分量/orientation
名称常量来自 ``..operator._gradient_flow_gluon_ope``。

物理背景、公式与约定
--------------------
* **通道与极化**（来自 ``operator._gradient_flow_gluon_ope``）：
  ``CHANNELS = ("unpolarized", "helicity")``；
  ``POLARIZATION_FOR_CHANNEL`` 映射 unpolarized→``nopol``、helicity→
  ``pol35``（两点函数投影通道）；**所有 ratio 的分母 C2 固定使用
  ``nopol``**（``denominator_polarization='nopol'``，取两点函数 channel
  0），两个通道共享同一 ``c2_mean`` 分母，校验器强制 ``c2[0]==c2[1]``。
  ``ORIENTATIONS = ("plus_z_raw", "minus_z_raw", "even_sum",
  "odd_difference")`` 对应 z 方向 Wilson 线 ±z 与其线性组合：
  ``even_sum = plus_z_raw + minus_z_raw``、
  ``odd_difference = plus_z_raw - minus_z_raw``；
  ``COMPONENTS = ("combined", "Mtiti", "Mijij", "ti", "tj", "ij_single")``，
  其中 ``Mtiti=ti+tj``、``Mijij=2*ij``，``combined`` 在 unpolarized 为
  ``Mtiti-Mijij``、在 helicity 为 ``Mtiti+Mijij``（模块数值层不解释物理
  标签，仅保存/校验这些键与线性恒等式）。
* **单观测量估计量**（``covariance_ratio_estimator``）：
  输入 ``operator=(Nconf,Nobservable,Nsource)``、
  ``correlator=(Nconf,Nsource,Nmomentum)``（全部转 complex128 并拒绝
  非有限值），可选 ``denominator_correlator``。定义
  ``oc_mean_source = mean_source(O·C2)``（形状 ``(Nobs,Nmom)``），
  ``o_times_c_mean_source = mean_source(sum_conf O · sum_conf C2)``，则中心
  ``C3 = mean_conf(oc_mean_source) - o_times_c_mean_source/Nconf^2``
  （即 ensembled
  ``<C2·O> - <C2><O>`` 的源/组态平均，保留完整复数）；
  分母 ``C2 = mean_{conf,source}(denominator)``（形状 ``(Nmom,)``；
  ``denominator_mode='real'`` 时先将 denominator 取实部，默认
  ``'complex'`` 保留完整复数）。ratio 的中心值不直接由本函数返回，而是
  调用方以 ``C3 / C2[None,:]`` 形成（``calculate_gradient_flow_ratios``
  与 ``validate_*`` 校验该关系）。
* **delete-one jackknife**：对每个组态 n 用其余 nconf-1 个组态重新构造
  ``C3_jk[n]`` 与 ``C2_jk[n]``（通过全和减去自身并除以 ``nconf-1``，
  等价于 leave-one-out ensemble 均值），``ratio_jackknife[n] =
  C3_jk[n]/C2_jk[n][None,:]``；``jk_mean = mean_n ratio_jackknife``；
  偏差修正 ``ratio_jackknife_bias_corrected = N * (C3_central/C2_central)
  - (N-1) * jk_mean``；误差
  ``error_real = sqrt((N-1)/N * Σ_n (Re R_n - Re mean)^2)``，
  ``error_imag`` 同理。所有复数数组保持 complex128；``error_real/
  error_imag`` 为实数 float64。``do_jackknife=False`` 时 jackknife
  均值/偏差/误差返回全 NaN（复数位置为 NaN+1j*NaN），且不允许
  ``return_jackknife=True``。分母出现 0 或非有限值抛
  ``FloatingPointError``（fail-closed）。
* **helical 物理相位**：统计层全程复数是核心约定；只有
  ``physical_helicity_ratio`` 在显示/物理投影阶段才取
  ``Re[-i R_H] = Im(R_H)``，默认取 helicity 通道
  ``odd_difference`` orientation 的 ``Mtiti - Mijij``（component 索引
  1−2）；``helicity_diagnostic_T_plus_S`` 取 ``Mtiti+Mijij``；显式
  ``component=None`` 返回该 orientation 全部 component 供诊断。
* **schema/轴约定**：
  - 基础 ``RATIO_SCHEMA='gradient_flow_gluon_ratio_v2'``：
    ``calculate_gradient_flow_ratios`` 输出 ratio 轴
    ``(channel=2, z_orientation=4, component, direction, z, tsep,
    insertion, momentum_abs)``；``valid_insertion_mask`` 形状
    ``(ntsep, max(tseps)+1)`` 仅 ``insertion <= tsep`` 为 True，其余位置
    ratio/c3/jackknife 全为 NaN；``tseps`` 对应 twopt 的 tsep 轴（按给定
    顺序，可非连续，不要求排序）。
  - ``TMD_RATIO_SCHEMA='gradient_flow_gluon_tmd_ratio_v2'``：
    ``calculate_gradient_flow_tmd_ratios`` 在 OPE 轴插入显式 ``b`` 轴，
    输出轴 ``(channel, z_orientation, component, direction, z, b, tsep,
    insertion, momentum_abs)``；内部先把 ``(z,b)`` 按 C order
    **z-major, b-minor** 展平为 ``z*nb`` 交给基础核心，再还原；
    ``b_values`` 为用户给定互不重复的整数格点横距（单位
    ``b_unit='lattice_spacing_a'``，即格距 a，不是 fm），metadata 记录
    ``base_schema=RATIO_SCHEMA``。
  - ``TMD_RATIO_2D_SCHEMA='gradient_flow_gluon_tmd_ratio_2d_v3'``：
    ``calculate_gradient_flow_tmd_ratios_2d`` 输入 ``(conf,2,4,comp,z,
    b_x,b_y,t)`` 八轴 OPE，输出十轴 ratio
    ``(channel,z_orientation,component,direction,z,b_x,b_y,tsep,insertion,
    momentum_abs)``；内部按 C order **z-major, bx-middle, by-minor** 展平
    ``(z,bx,by)`` 后复用基础核心再还原；元数据校验 ``b_x_values``/
    ``b_y_values``（互异整数）、``z_dir``/``b_x_dir``/``b_y_dir`` 为互异
    空间方向 0/1/2、``transverse_order`` 为 (0,1) 或 (1,0)；
    ``observable_flatten_order='z_major_bx_middle_by_minor_c_order'``，
    ``base_schema=RATIO_SCHEMA``。
  - **跨组态封装**（``*_from_configurations``）：不接收整块 stack，而接收
    ``{conf_id: array}`` 字典与显式有序 ``conf_ids``；逐组态校验源分辨
    形状（禁止 source 平均后的 1D/缺 source 输入），再按给定 conf 顺序
    ``np.stack(ope)``、``np.stack(twopt, axis=2)`` 调对应 calculate；
    附加审计元数据 ``conf_ids``（tuple）、``source_resolved_c2=True``、
    ``c2_source_length``、``input_index_schema=
    'explicit_source_resolved_configuration_order'``、
    ``input_index_sha256=sha256(conf_ids as <i8 C order)``、
    ``resampling_kind='delete_one_jackknife'`（若 do_jackknife）或
    ``'central_only'``。注意基础 ``covariance_ratio_estimator`` 始终要求
    ``nconf>=2``（即使 do_jackknife=False），因此这些入口实际需要至少
    2 个组态。
* **精度/容差**：计算前通过 ``_input_complex_precision`` 记录输入是否含
  complex64 dtype（由 ``np.asarray(value).dtype`` 判断；任何输入含
  complex64 则记 ``'complex64'``，否则记 ``'complex128'``，内部仍一律
  提升为 complex128）。校验 orientation 线性恒等式与 helicity odd z=0
  时按该精度选容差：complex64 用 ``rtol=3e-5, atol=2e-6``；complex128
  用 ``rtol=5e-12, atol=1e-10``；``equal_nan=True`` 容忍两边同为 NaN
  （仅在对应位置有效/允许 NaN 时；有效 insertion 的有限性另有校验）。
* **恒等式检查**：在 ``component`` 数为 6 且 labels 恰为 ``COMPONENTS``
  时，校验器检查
  ``ratio[:, even_sum] ≈ ratio[:, plus_z_raw] + ratio[:, minus_z_raw]``
  与 ``ratio[:, odd_difference] ≈ ratio[:, plus_z_raw] -
  ratio[:, minus_z_raw]``，以及 helicity 通道 odd_difference 在 z=0
  有效插入位置的 ratio（与 c3_mean）为 0；custom labels/非 6 分量时
  跳过这些物理恒等式检查。校验器是 fail-closed：返回 ``True`` 或抛
  ``ValueError``（含具体字段/形状/恒等式消息），不修改结果字典。

主要公开 API
------------
* :func:`covariance_ratio_estimator` — 单观测量 ensemble C3/C2 与
  delete-one jackknife 均值/偏差/误差（支持 ``denominator_mode``）。
* :func:`calculate_gradient_flow_ratios` — schema-v2 全通道/方向/z/
  tsep/insertion 复数 ratio 统计结果字典。
* :func:`calculate_gradient_flow_tmd_ratios` — 显式 ``(z,b)`` 横距 b
  轴的 TMD ratio-v2 结果（复用同一核心与 flatten 顺序）。
* :func:`calculate_gradient_flow_tmd_ratios_2d` — 显式
  ``(z,b_x,b_y)`` 的 ratio-v3 结果（含方向/transverse_order 元数据）。
* :func:`calculate_gradient_flow_tmd_ratios_from_configurations`、
  :func:`calculate_gradient_flow_tmd_ratios_2d_from_configurations` —
  按显式 ``conf_ids`` 堆叠 source-resolved 字典输入的审计封装。
* :func:`physical_helicity_ratio` — 取 helicity 的 ``Re[-i R_H]``
  物理/诊断相位投影（默认 Mtiti−Mijij）。
* :func:`validate_gradient_flow_ratio_results`、
  :func:`validate_gradient_flow_tmd_ratio_results`、
  :func:`validate_gradient_flow_tmd_ratio_2d_results` — 三层 schema/
  形状/dtype/元数据/恒等式校验（返回 True 或 ValueError）。
* ``calculate_ratios`` — ``calculate_gradient_flow_ratios`` 的兼容别名
  （同一函数对象）。
* 常量：``RATIO_SCHEMA``、``TMD_RATIO_SCHEMA``、
  ``TMD_RATIO_2D_SCHEMA``、``POLARIZATION_FOR_CHANNEL``。
内部辅助：``_as_complex128``（有限 complex128 校验转换）、
``_input_complex_precision``（输入精度标记）、
``_orientation_identity_matches``（容差比较线性 orientation 恒等式）、
``_validate_tseps``（tsep 整数唯一/范围校验）、
``_component_labels_for_count``（component 标签生成/唯一性）、
``_reshape_ratio_z_b`` / ``_reshape_ratio_z_bx_by``（还原 flatten
observable 轴）、``_validate_tmd_ratio_2d_metadata``（2D 横距/方向
metadata 校验）。

数据流与上下游
--------------
上游：OPE 场强/对偶场强组合与两点函数由 operator/contraction 工作流
生成，调用方把 OPE 打包成六/七/八轴数组、C2 打包成六轴数组（或按
conf_id 字典交给 *_from_configurations）；tseps 为与 twopt tsep 轴对应
的格点时间列表；b_values/b_x_values/b_y_values 为格距 a 单位整数网格。
下游：结果字典（数组 + schema + 轴名 + 元数据 + 可选 jackknife samples）
交给 ``analyze_full_production`` 做 PDF/TMD 链、交给
``physical_helicity_ratio`` 做 helicity 虚部投影、并在持久化/回归前经
``validate_*`` 校验；``pyqcd/testing/_gradient_flow_gluon_contract.py``
与 ``cross_reference_donghx.py`` 对照参考实现锁定数值/轴/审计语义。
本模块无文件 IO、无随机数、无全局状态；所有数组在返回前为 numpy
complex128/float64（输入 torch/cupy 也会经 ``np.asarray`` 转到主机
numpy）。

最小使用示例
------------
>>> import numpy as np
>>> RATIO_SCHEMA
'gradient_flow_gluon_ratio_v2'
>>> physical_helicity_ratio(np.zeros((2, 4, 3)))
0.0
>>> ratio_like = np.zeros((2, 4, 6), dtype=complex)
>>> physical_helicity_ratio(ratio_like, orientation="even_sum",
...                         component="Mtiti").shape
(6,)
>>> calculate_ratios is calculate_gradient_flow_ratios
True

注意事项与边界
--------------
* **numpy/精度边界**：``_as_complex128`` 把输入统一为 numpy complex128
  并拒绝任何 NaN/Inf；``_input_complex_precision`` 在转换前记录输入
  是否含 complex64（影响校验容差），但不改变计算精度（计算总用
  complex128）。输出复数 dtype 恒为 complex128；``float`` 误差为
  float64；不保留原后端/设备。
* **nconf 要求**：``covariance_ratio_estimator`` 显式要求 ``nconf>=2``；
  ``calculate_gradient_flow_ratios`` 在 ``do_jackknife=True`` 且 nconf<2
  时提前 ValueError，但 ``do_jackknife=False`` 时仍需底层 estimator
  nconf>=2 才能完成（否则 estimator 报错）。nconf=2 的 delete-one 每行
  仅基于另 1 个组态，统计量仍按公式计算，不做额外有效性门。实际生产
  重采样/统计门由上层负责。
* **tseps/b 元数据**：``_validate_tseps`` 只要求整数、不重复、
  ``0<=tsep<Nt``；不要求升序/连续。``b_values``/``b_x_values``/
  ``b_y_values`` 只要求互异整数（可含负/0，按格距 a 单位），不检查
  物理范围/顺序；2D 元数据另要求三空间方向互异且为 0/1/2、
  ``transverse_order in {(0,1),(1,0)}``。
* **invalid insertion**：``insertion>dt`` 的位置在 calculate 输出中保持
  NaN（c3/ratio/jackknife 均如此）；``valid_insertion_mask[dt_index,
  :dt+1]=True``。验证器要求 valid 位置 finite（c3/ratio/jackknife 均值
  等；误差在 do_jackknife 时还需 >=0）且 invalid 位置恒为 NaN（复数
  为 NaN+1jNaN 满足 np.isnan；注意 ``~valid`` 用 ``np.isnan(...).all()``
  检查，复数 NaN 两分量均 NaN 才通过；代码构造确实为 nan+1j*nan）。
* **do_jackknife=False**：jackknife 四个字段（mean/bias/error_real/imag）
  必须全 NaN；``return_jackknife=True`` 或
  ``store_jackknife_samples=True`` 被禁止（ValueError）；验证器若见
  ``ratio_jackknife_samples`` 且 do_jackknife False 抛错；报告/后续若
  需要中心 ratio 须用 c3_mean/c2_mean 自定义（无 jackknife 字段可显示）。
* **denominator_mode**：默认 ``'complex'``（ratio-v3 约定，分母保留复数
  C2）；``'real'`` 仅在分母先行取实部（用于对照 ``donghx``/
  ``ensemble_covariance_ratio`` 约定），分子 C3 仍为完整复数 C2 构造，
  不将分子投影实部；非 'complex'/'real' 抛 ValueError。
* **校验器严格性/边界**：验证器要求 schema 字段、轴名元组、labels 元组
  完全匹配、``c2_mean`` 复有限非零且两通道相等、ratio 与 c3 中心关系
  ``c3/[c2]`` 在有效位置 ``rtol=5e-12/atol=1e-10`` 一致；orientation
  恒等式与 odd z=0 只在标准 6 分量 labels 时检查（custom labels 可跳过
  物理恒等式但其余 schema/形状仍强制）；``nconf`` 若传入必须 >=2，
  且与 samples 的最后一维及跨组态 ``conf_ids`` 长度一致。
* **冻结/兼容契约**：schema 字符串、轴名顺序、flatten 顺序字符串、
  元数据处理/审计字段（conf_ids/sha256/resampling_kind/
  input_index_schema）和 ``POLARIZATION_FOR_CHANNEL`` 映射都由
  ``_gradient_flow_gluon_contract`` 等测试锁定；改动会破坏下游产物
  兼容性。不要在本模块加入 I/O、绘图、随机或物理状态门（上游层职责）。
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..operator._gradient_flow_gluon_ope import (
    CHANNELS, COMPONENTS, ORIENTATIONS,
)


# 通道→两点函数极化标签：unpolarized 用 nopol；helicity 用完整 pol35 复数 C2。
POLARIZATION_FOR_CHANNEL = {
    "unpolarized": "nopol",
    "helicity": "pol35",
}
# 三层结果 schema 版本字符串（写入每份 result 并用于验证器严格比对/兼容性）。
RATIO_SCHEMA = "gradient_flow_gluon_ratio_v2"
TMD_RATIO_SCHEMA = "gradient_flow_gluon_tmd_ratio_v2"
TMD_RATIO_2D_SCHEMA = "gradient_flow_gluon_tmd_ratio_2d_v3"


def _as_complex128(value, name):
    """将任意数组/列表值转成 numpy complex128 并校验全部有限（拒绝 NaN/Inf）。

    Args:
        value: 可转 ``np.asarray`` 的输入（标量/列表/ndarray/张量等）；
            实数、虚数、复数 dtype 均可。
        name: 错误信息中的参数名（字符串，如 ``"operator"``/``"correlator"``）。
    Returns:
        形状与输入一致的 ``np.complex128`` ndarray；标量输入返回 0 维
        complex128 数组（NumPy scalar/0-d array）。
    Raises:
        ValueError: 转换结果中任一元素不是有限值（NaN/±Inf），消息为
            ``f"{name} 含非有限值"``；转换失败（不可转换 dtype/对象）由
            ``np.asarray`` 抛 TypeError/ValueError。
    Notes:
        本模块所有核心入口在计算前用此函数把 OPE/C2/分母统一提升为
        complex128；因此内部算术精度固定、不受输入 complex64/float 影响。
        该函数不检查形状/维数或 dtype 语义，仅做“可复数化 + 全有限”门。
    """
    # 统一提升为 complex128 并 fail-closed 拒绝 NaN/±Inf（不保留原 dtype）。
    array = np.asarray(value, dtype=np.complex128)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} 含非有限值")
    return array


def _input_complex_precision(*values):
    """Return the weakest complex precision among analysis inputs.

    详细说明
    --------
    在把输入提升为 complex128 之前记录“最弱输入复数精度”，用于给
    orientation/odd-z0 校验选择容差。对每个 value 尝试
    ``np.asarray(value).dtype``（TypeError/ValueError 时按 complex128
    处理）；仅当 dtype 集合中恰有 ``complex64`` 时返回 ``'complex64'``，
    其他（含 float32/float64/int/complex128/异常）均返回
    ``'complex128'``。该标记只是诊断/容差元数据，不会把计算切到
    complex64；输出 result 的 ``input_precision`` 字段由它生成。无显式
    异常/副作用，不改 input。
    """
    dtypes = []
    for value in values:
        try:
            dtypes.append(np.asarray(value).dtype)
        except (TypeError, ValueError):
            # 无法探测 dtype 的输入按最保守 complex128 处理，不抬高容差。
            dtypes.append(np.dtype(np.complex128))
    # 只有输入中出现 complex64 才降为 complex64 容差档（计算仍用 complex128）。
    return (
        "complex64" if np.dtype(np.complex64) in dtypes
        else "complex128")


def _orientation_identity_matches(target, left, right, sign, precision):
    """Compare linear orientation identities with cancellation-aware scale.

    详细说明
    --------
    Args:
        target: 待检查的 lhs 数组（如 ``ratio[:, even_sum]``）。
        left, right: 右端两个操作数数组（如 plus_z_raw/minus_z_raw）；
            与 target 可广播/同形（源码按元素向量化比较，无显式 shape 校验）。
        sign: +1.0 或 -1.0，计算 ``expected = left + sign*right``。
        precision: ``'complex64'`` 或 ``'complex128'``；决定容差：
            complex64: ``rtol=3e-5, atol=2e-6``；complex128:
            ``rtol=5e-12, atol=1e-10``。其它值抛 ValueError。
    Returns:
        与广播结果同形的 bool ndarray：``|target-expected| <= tolerance``
        或 target/expected 同时为 NaN。tolerance 采用
        ``atol + rtol*(|left|+|right|)``（对消-aware scale，不用可能为
        0 的 target/expected 差做分母）。
    Raises:
        ValueError: precision 非法；形状不兼容由 NumPy 广播抛错。
    Notes:
        用于校验 even_sum=plus+minus 与 odd_difference=plus-minus 两条
        orientation 线性恒等式；不把 NaN 当失败仅当两边同时 NaN（容错
        无效 insertion 区域在调用方 mask 后仍可能遇 NaN 的边界）。
    """
    target = np.asarray(target)
    left = np.asarray(left)
    right = np.asarray(right)
    expected = left + sign * right
    if precision == "complex64":
        # Ratio construction performs several complex divisions before the
        # orientation identity; 3e-5 of the operand scale covers that
        # accumulation without using the possibly near-zero difference.
        rtol, atol = 3e-5, 2e-6
    elif precision == "complex128":
        rtol, atol = 5e-12, 1e-10
    else:
        raise ValueError("input_precision 必须是 complex64/complex128")
    # cancellation-aware 容差：用操作数绝对值和而非可能接近零的差值做相对缩放。
    tolerance = atol + rtol * (np.abs(left) + np.abs(right))
    matches = np.abs(target - expected) <= tolerance
    # 两边同时 NaN 也视为匹配（布尔/复数 NaN 的逐点容错）。
    both_nan = np.isnan(target) & np.isnan(expected)
    return matches | both_nan


def _validate_tseps(tseps, nt):
    """校验 tseps 列表：整数、非 bool、唯一且 0 <= tsep < nt。

    详细说明
    --------
    Args:
        tseps: 可迭代的 tsep 列表（每个元素应为 Python int 或
            ``np.integer``，不允许 bool/``np.bool_``）；顺序保留、不要求
            升序/连续。
        nt: 时间轴长度 ``Nt``（通常为 OPE 最后轴）；要求 tseps 的值满足
            ``0 <= tsep < nt``（这里 ``nt`` 用作上界，源码用
            ``min(values)<0 or max(values)>=nt`` 判定）。
    Returns:
        list[int]：逐元素转 Python int 后的列表，长度与顺序同输入，
        无重复。
    Raises:
        ValueError: 空序列（"tseps 不能为空"）；含非整数/bool
            （"tseps 必须是整数"）；有重复（"tseps 不得重复"）；最小值<0
            或最大值>=nt（"tseps 必须满足 0 <= tsep < Nt"）。
    Notes:
        返回后用于 ``calculate_gradient_flow_ratios`` 中与 twopt 的 tsep
        轴长度比较（必须相等）、``max_tsep=max(tseps)`` 决定 insertion
        轴长度 max_tsep+1、以及有效 mask 的 ``insertion <= dt`` 匹配。
        空输入因提前返回 min/max 前就检查。
    """
    values = list(tseps)
    if not values:
        raise ValueError("tseps 不能为空")
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in values):
        raise ValueError("tseps 必须是整数")
    values = [int(value) for value in values]
    if len(set(values)) != len(values):
        raise ValueError("tseps 不得重复")
    if min(values) < 0 or max(values) >= nt:
        raise ValueError("tseps 必须满足 0 <= tsep < Nt")
    return values


def covariance_ratio_estimator(operator, correlator, do_jackknife=True,
                               denominator_correlator=None,
                               return_jackknife=False,
                               denominator_mode="complex"):
    """计算一个插入量的 disconnected ratio 和 delete-one jackknife。

    Args:
        operator: ``(Nconf, Nobservable, Nsource)``，完整复数 OPE。
        correlator: ``(Nconf, Nsource, Nmomentum)``，C3 covariance 所用
            投影；unpolarized 使用 nopol，helicity 使用 pol35。
        do_jackknife: 是否生成 Nconf 个 delete-one 样本。
        denominator_correlator: ratio 分母的 C2；省略时使用 correlator。
        denominator_mode: ``"complex"``（默认，ratio-v3 约定）或
            ``"real"``（`ensemble_covariance_ratio`/donghx 约定，取
            denominator C2 的实部）。disconnected 分子始终使用复数 C2。

    Returns:
        ``(c3_central, c2_central, ratio_jk_mean,
        ratio_jk_bias_corrected, error_real, error_imag)``。
        central ratio 不做实部/虚部截断。

    详细实现与返回契约
    ------------------
    * 参数补充：``operator`` 形状 ``(Nconf, Nobservable, Nsource)``，
      ``correlator`` 形状 ``(Nconf, Nsource, Nmomentum)``，均经
      ``_as_complex128`` 转 complex128 并拒绝 NaN/Inf；``Nconf`` 必须 >=2
      （delete-one 至少两份），``Nobservable/Nsource/Nmomentum`` 可任意
      正整数但 ``operator.shape[0]==correlator.shape[0]``、
      ``operator.shape[2]==correlator.shape[1]`` 且
      ``denominator_correlator.shape==correlator.shape``（否则
      ValueError）。``denominator_mode`` 仅 ``'complex'``（默认，分母保留
      复数）或 ``'real'``（先 ``np.real(denominator)``；注意分子 C3 仍
      用完整复数 correlator 计算，不投影实部）；其它抛 ValueError。
    * ``return_jackknife`` 必须是 bool/np.bool_（否则 ValueError），且
      只在 ``do_jackknife`` 为真时允许（否则 ValueError）；``do_jackknife``
      本身用真值分支（函数未显式类型校验，应传 bool）。
    * **中心量**：
      ``sum_o = sum_conf op``、``sum_c = sum_conf c2``、
      ``sum_denominator = sum_conf denominator``；
      ``oc_mean_source = einsum('nos,nsp->op', op, c2)/Nsource``；
      ``o_times_c_mean_source = einsum('os,sp->op', sum_o, sum_c)/Nsource``；
      ``c3_central = oc_mean_source/Nconf - o_times_c_mean_source/Nconf²``
      （形状 ``(Nobs,Nmom)`` complex128）；
      ``c2_central = mean(sum_denominator, axis=0)/Nconf``（形状
      ``(Nmom,)``；实模式下 dtype 可为 float64）。任一 ``c2_central``
      非有限或 ==0 抛 ``FloatingPointError``。中心 ratio 不在本函数内
      返回，调用方以 ``c3_central / c2_central[None,:]`` 得到（无实虚截断）。
    * **do_jackknife=False**：返回
      ``(c3_central, c2_central, nan_complex, nan_complex.copy(), nan_real,
      nan_real.copy())``，其中均值/偏差数组 shape ``(Nobs,Nmom)`` complex
      NaN+1jNaN、误差 shape ``(Nobs,Nmom)`` float NaN；
      ``return_jackknife=True`` 已在入口拒绝。
    * **jackknife**：令 ``N=Nconf, nminus=N-1``；
      逐 conf 的 own 量
      ``own_oc = einsum('nos,nsp->nop', op, c2)/Nsource``、
      ``own_o_times_total_c = einsum('nos,sp->nop', op, sum_c)/Nsource``、
      ``total_o_times_own_c = einsum('os,nsp->nop', sum_o, c2)/Nsource``；
      ``c3_jackknife = (oc_mean_source[None]-own_oc)/nminus -
      (o_times_c_mean_source[None]-own_o_times_total_c-
      total_o_times_own_c+own_oc)/(nminus²)``（即剔除 conf n 后的 C3，
      形状 ``(N,Nobs,Nmom)``）；
      ``c2_jackknife = (mean(sum_denominator,axis=0)[None] -
      mean(denominator,axis=1))/nminus``（剔除 n 后的来源平均 C2，形状
      ``(N,Nmom)``；非有限或 ==0 抛 FloatingPointError）；
      ``ratio_jackknife = c3_jackknife / c2_jackknife[:,None,:]``（形状
      ``(N,Nobs,Nmom)``）；``jk_mean=mean(ratio_jackknife,axis=0)``；
      ``jk_bias_corrected = N*(c3_central/c2_central[None]) - nminus*jk_mean``；
      ``error_real=sqrt((nminus/N)*Σ((ratio_jackknife.real-jk_mean.real)²))``、
      ``error_imag`` 对虚部同理（各自形状 ``(Nobs,Nmom)`` float64）。
    * Returns（固定 6 元组，``return_jackknife=True`` 追加
      ``ratio_jackknife`` 为第 7 项）：
      ``(c3_central, c2_central, jk_mean, jk_bias_corrected, error_real,
      error_imag[, ratio_jackknife])``。
      ``calculate_gradient_flow_ratios`` 将前 6 项 reshape/分配进各输出轴
      并计算 central ratio ``c3_one/c2_one[None,:]``。
    * Raises：ValueError（mode/类型/形状/轴不匹配/nconf<2/
      return_jackknife 与 do_jackknife 冲突）；FloatingPointError（中心或
      jackknife 分母零/非有限）。无文件/绘图/随机副作用。
    """
    if denominator_mode not in ("complex", "real"):
        raise ValueError(
            f"denominator_mode 必须是 'complex' 或 'real'，收到 {denominator_mode!r}")
    op = _as_complex128(operator, "operator")
    c2 = _as_complex128(correlator, "correlator")
    denominator = (
        c2 if denominator_correlator is None
        else _as_complex128(denominator_correlator, "denominator_correlator")
    )
    if denominator_mode == "real":
        denominator = np.real(denominator)
    if not isinstance(return_jackknife, (bool, np.bool_)):
        raise ValueError("return_jackknife 必须是布尔值")
    return_jackknife = bool(return_jackknife)
    if return_jackknife and not do_jackknife:
        raise ValueError(
            "return_jackknife=True 要求 do_jackknife=True")
    if op.ndim != 3 or c2.ndim != 3:
        raise ValueError(
            f"需要 operator=(conf,observable,source)、C2=(conf,source,momentum)，"
            f"收到 {op.shape} 与 {c2.shape}")
    if op.shape[0] != c2.shape[0] or op.shape[2] != c2.shape[1]:
        raise ValueError(f"operator/C2 轴不匹配: {op.shape}, {c2.shape}")
    if denominator.shape != c2.shape:
        raise ValueError(
            f"denominator C2 形状必须与 correlator 一致: "
            f"{denominator.shape} != {c2.shape}")
    nconf = int(op.shape[0])
    if nconf < 2:
        raise ValueError("delete-one ratio 至少需要两个组态")
    nsource = int(op.shape[2])

    # 全组态/全 source 的和；central C3 由 <O·C2> - <O><C2>（均先对 source 平均）
    # 计算：einsum n=conf, s=source, o=observable, p=momentum。
    sum_o = np.sum(op, axis=0)
    sum_c = np.sum(c2, axis=0)
    sum_denominator = np.sum(denominator, axis=0)
    oc_mean_source = np.einsum("nos,nsp->op", op, c2, optimize=True) / nsource
    o_times_c_mean_source = (
        np.einsum("os,sp->op", sum_o, sum_c, optimize=True) / nsource
    )
    # mean_conf(<O*C2>) - mean_source(<O><C2>) = 中心 C3 (Nobs,Nmom) 复数。
    c3_central = (
        oc_mean_source / nconf
        - o_times_c_mean_source / (nconf * nconf)
    )
    # 分母仅对 source 与 conf 平均得 (Nmom,)；real 模式已在入口取 real。
    c2_central = np.mean(sum_denominator, axis=0) / nconf
    if (np.any(~np.isfinite(c2_central))
            or np.any(c2_central == 0.0)):
        raise FloatingPointError(
            "ratio denominator C2 contains zero/non-finite value")

    # 无 jackknife 时所有 jackknife 字段填 NaN（复数全 nan+1jnan，实数全 nan）。
    shape = c3_central.shape
    nan_complex = np.full(shape, np.nan + 1j * np.nan, dtype=np.complex128)
    nan_real = np.full(shape, np.nan, dtype=np.float64)
    if not do_jackknife:
        result = (
            c3_central, c2_central, nan_complex,
            nan_complex.copy(), nan_real, nan_real.copy(),
        )
        return result

    # 逐组态 own 项：O_n*C2_n、O_n*ΣC2、ΣO*C2_n 的 source 平均（形状 n,o,p）。
    nminus = nconf - 1
    own_oc_mean_source = np.einsum(
        "nos,nsp->nop", op, c2, optimize=True
    ) / nsource
    own_o_times_total_c = np.einsum(
        "nos,sp->nop", op, sum_c, optimize=True
    ) / nsource
    total_o_times_own_c = np.einsum(
        "os,nsp->nop", sum_o, c2, optimize=True
    ) / nsource
    # leave-one-out C3_n：剩余 nminus 组态的 <O*C2> 减剩余 O 均值*C2 均值。
    c3_jackknife = (
        (oc_mean_source[None, ...] - own_oc_mean_source) / nminus
        - (
            o_times_c_mean_source[None, ...]
            - own_o_times_total_c
            - total_o_times_own_c
            + own_oc_mean_source
        ) / (nminus * nminus)
    )
    # leave-one-out 分母 C2_n（按 momentum 向量）：(全 source 平均和 - 本组态 source 平均)/nminus。
    c2_jackknife = (
        np.mean(sum_denominator, axis=0)[None, :]
        - np.mean(denominator, axis=1)
    ) / nminus
    if (np.any(~np.isfinite(c2_jackknife))
            or np.any(c2_jackknife == 0.0)):
        raise FloatingPointError(
            "delete-one ratio denominator C2 contains zero/non-finite value")
    # 每个 leave-one-out replica 的 ratio：C3_jk(n,o,p)/C2_jk(n,p)，p 轴广播。
    ratio_jackknife = (
        c3_jackknife / c2_jackknife[:, None, :]
    )
    jk_mean = np.mean(ratio_jackknife, axis=0)
    # 偏差修正：N*theta_central - (N-1)*mean_jk（典型 jackknife bias correction）。
    jk_bias_corrected = (
        nconf * (c3_central / c2_central[None, :])
        - nminus * jk_mean
    )
    # 标准 delete-one 误差 sqrt((N-1)/N * Σ(R_n - mean)^2)，实/虚部分开。
    prefactor = nminus / nconf
    error_real = np.sqrt(
        prefactor * np.sum(
            (ratio_jackknife.real - jk_mean.real) ** 2, axis=0
        )
    )
    error_imag = np.sqrt(
        prefactor * np.sum(
            (ratio_jackknife.imag - jk_mean.imag) ** 2, axis=0
        )
    )
    result = (
        c3_central, c2_central, jk_mean, jk_bias_corrected,
        error_real, error_imag,
    )
    # 可选追加完整 leave-one-out complex ratio 数组（形状 (N,Nobs,Nmom)）。
    if return_jackknife:
        return result + (ratio_jackknife,)
    return result


def _component_labels_for_count(ncomp, component_labels):
    """根据 component 轴长度生成/校验组件标签元组。

    Args:
        ncomp: component 轴长度（非负整数）。
        component_labels: 可选用户标签序列；None 时按 ncomp 自动选：
            ncomp==len(COMPONENTS)==6 -> ``COMPONENTS``；
            ncomp==3 -> ``COMPONENTS[:3]``（``combined``/``Mtiti``/``Mijij``）；
            其它 -> ``tuple(f"component_{i}" for i in range(ncomp))``。
    Returns:
        tuple：长度恰为 ``ncomp`` 且元素互不重复的标签元组；用户传入时
        保留原值（通常为字符串），自动生成时为 str。
    Raises:
        ValueError: 标签长度与 ncomp 不等，或标签有重复（消息
            "component_labels 必须与 component 轴一一对应且不重复"）。
    Notes:
        仅做长度/唯一性校验；不强制标签必须是 COMPONENTS 子集（自定义
        标签允许，但会让验证器跳过 orientation/odd-z0 物理恒等式检查）。
        ncomp=0 且 component_labels=None 会返回空元组（调用方
        calculate_* 在进入该函数前已拒绝 ncomp<=0，故正常路径不会出现）。
    """
    if component_labels is None:
        if ncomp == len(COMPONENTS):
            labels = COMPONENTS
        elif ncomp == 3:
            labels = COMPONENTS[:3]
        else:
            labels = tuple(f"component_{index}" for index in range(ncomp))
    else:
        labels = tuple(component_labels)
    if len(labels) != ncomp or len(set(labels)) != len(labels):
        raise ValueError("component_labels 必须与 component 轴一一对应且不重复")
    return labels


def calculate_gradient_flow_ratios(ope, twopt, tseps, do_jackknife=True,
                                   component_labels=None,
                                   store_jackknife_samples=False,
                                   denominator_mode="complex"):
    """按参考 ratio-v2 轴构造所有 channel/orientation/component ratio。

    Args:
        ope: ``(conf,2,4,ncomp,nz,Nt)`` complex OPE。
        twopt: ``(2,ndirection,conf,ntsep,Nt,nmomentum)`` complex C2；
            channel 0 必须为 nopol，channel 1 为 pol35。
        tseps: 与 twopt 的 ``ntsep`` 轴对应的 separation 列表。

    Returns:
        字典，包含 `c3_mean`、`c2_mean`、`ratio`、jackknife 统计和
        `valid_insertion_mask`。ratio 轴为
        ``(channel,orientation,component,direction,z,tsep,insertion,momentum)``。

    详细契约（轴、算法步骤、输出字段与边界）
    ----------------------------------------
    * **输入形状/验证**（全部在函数入口）：
      - ``ope``：转换前先记录 ``input_precision``；之后
        ``_as_complex128`` 要求 ndim==6，形状
        ``(nconf, nch=2, norient=4, ncomp, nz, nt)``；要求
        ``(nch,norient)==(len(CHANNELS),len(ORIENTATIONS))==(2,4)``，
        ``ncomp,nz,nt > 0``。
      - ``twopt``：ndim==6，形状
        ``(nch2=2, ndir, nconf2, ndt, nt2, nmom)``；要求
        ``nch2==nch``、``nconf2==nconf``、``nt2==nt``；``ndir/nmom`` 不
        显式要求 >0（但无 direction 时输出 direction 轴为空且内部不调用
        estimator，属非法边界，调用方须给 >0）。``t`` 与 ``source`` 轴
        长度必须一致（nt2==nt）。
      - ``tseps``：经 ``_validate_tseps(tseps, nt)`` 得 list[int]，长度必须
        等于 ``ndt``（twopt tsep 轴），顺序即输出 tsep 轴索引顺序（不要求
        连续/升序）；``max_tsep=max(tseps)``。
      - ``do_jackknife``、``store_jackknife_samples`` 必须是 bool/np.bool_
        （否则 ValueError）；``store_jackknife_samples=True`` 且
        ``do_jackknife=False`` -> ValueError。
      - ``do_jackknife=True`` 且 ``nconf<2`` -> ValueError("jackknife
        至少需要两个组态")；``do_jackknife=False`` 时 nconf<2 会在底层
        estimator 报错（estimator 始终要求 nconf>=2）。
      - ``component_labels`` 经 ``_component_labels_for_count`` 校验。
      - ``denominator_mode`` 透传给 estimator（逐次调用校验
        'complex'/'real'；正常非空循环首次即验证）。
    * **输出形状**：
      ``out_shape=(2, 4, ncomp, ndir, nz, ndt, max_tsep+1, nmom)``，轴名
      ``("channel","z_orientation","component","direction","z","tsep",
      "insertion","momentum_abs")``。``c3_mean/ratio/jackknife_mean/
      jackknife_bias_corrected`` 为 complex128 初始全 NaN+1jNaN；
      ``ratio_jackknife_error_real/imag`` 为 float64 初始全 NaN；
      ``c2_mean`` 为 complex128，形状 ``(2, ndir, ndt, nmom)`，实际只由
      denominator channel0 计算并拷贝给两 channel（循环内赋值相同值，
      验证器强制两者相等）。
    * **循环与时间平移**：``source=np.arange(nt)``；对每个
      ``channel``、``direction``：
      - ``c2_by_dt = twopt[channel,direction]`` 形状
        ``(nconf, ndt, nt, nmom)``；``denominator_by_dt =
        twopt[0,direction]``（固定 channel0 nopol）；计算
        ``c2_mean[channel,direction] = np.mean(denominator_by_dt, axis=(0,2))``
        （对组态与 source 求平均，形状 ``(ndt,nmom)``）。
      - 对 ``insertion in range(max_tsep+1)``：
        ``shifted = np.take(ope[:,channel], (source+insertion)%nt, axis=-1)``
        （OPE 的最后一个 t 轴按 ``(t+insertion) mod nt`` 循环平移）；
        ``flat = shifted.reshape(nconf, norient*ncomp*nz, nt)`` —— 把
        observable 轴展平为 C order 的
        ``(orientation, component, z)``，source 仍为 nt。
      - 对每个 ``(dt_index, dt) in enumerate(tseps)``：若
        ``insertion > dt`` 直接 ``continue``（该组合保留初始 NaN）；
        否则调用
        :func:`covariance_ratio_estimator` 传入
        ``operator=flat``、``correlator=c2_by_dt[:,dt_index]``（形状
        ``(nconf,nt,nmom)``）、``denominator_correlator=
        denominator_by_dt[:,dt_index]``、``do_jackknife``、
        ``return_jackknife=store_jackknife_samples``、
        ``denominator_mode``。返回值逐个 reshape 到
        ``shape=(norient,ncomp,nz,nmom)``（C order 复原
        ``(orientation,component,z)``），写入各结果的
        ``[channel, :, :, direction, :, dt_index, insertion, :]`` 切片；
        central ratio 由 ``c3_one / c2_one[None,:]``（对每个 observable
        除以同一 Nmom 分母）得到；error 分实/虚部独立存储。
      - 若 ``store_jackknife_samples``：``ratio_jackknife_samples`` 形状
        ``out_shape+(nconf,)``（complex128），赋值时对
        ``samples_one``（形状 ``(nconf,Nobs,Nmom)``）先
        ``np.moveaxis(samples_one, 0, -1).reshape(shape+(nconf,))``，
        避免把 conf 轴与 observable 轴混在一个 reshape 中；两者顺序不同
        会得到错误散布（源码显式注释）。
    * **valid_insertion_mask**：形状 ``(ndt, max_tsep+1)`` bool，初始
      False；对 ``(index, dt)`` 设 ``mask[index, :dt+1]=True``。因此
      ``insertion<=dt`` 的切片有效，其余为 NaN（所有 c3/ratio/jackknife
      数组初始 NaN 并从未写入）。
    * **返回 dict 全部字段**：
      ``c3_mean``、``c2_mean``、``ratio``、``ratio_jackknife_mean``、
      ``ratio_jackknife_bias_corrected``、``ratio_jackknife_error_real``、
      ``ratio_jackknife_error_imag``、``valid_insertion_mask``、
      ``schema=RATIO_SCHEMA``、
      ``channel_labels=tuple(CHANNELS)``、
      ``z_orientation_labels=tuple(ORIENTATIONS)``、
      ``component_labels``、``direction_labels=tuple(range(ndir))``、
      ``axes=("channel","z_orientation","component","direction","z",
      "tsep","insertion","momentum_abs")``、
      ``polarization_for_channel=dict(POLARIZATION_FOR_CHANNEL)``、
      ``denominator_polarization="nopol"``、``denominator_mode``、
      ``do_jackknife``、``input_precision``；仅有
      ``ratio_jackknife_samples`` 当 ``store_jackknife_samples=True``
      （否则该键不存在，不是 None）。
    * **Raises**：ValueError（上述 shape/type/tsep/label 校验失败）；
      FloatingPointError 由 estimator 在分母零/非有限时抛出；
      MemoryError 等由 NumPy 抛出。所有输入必须可转 numpy，输出不含
      文件/元数据之外副作用；不修改输入数组（除 asarray 转换/复制）。
    """
    if not isinstance(do_jackknife, (bool, np.bool_)):
        raise ValueError("do_jackknife 必须是布尔值")
    do_jackknife = bool(do_jackknife)
    if not isinstance(store_jackknife_samples, (bool, np.bool_)):
        raise ValueError("store_jackknife_samples 必须是布尔值")
    store_jackknife_samples = bool(store_jackknife_samples)
    if store_jackknife_samples and not do_jackknife:
        raise ValueError(
            "store_jackknife_samples=True 要求 do_jackknife=True")
    input_precision = _input_complex_precision(ope, twopt)
    ope = _as_complex128(ope, "ope")
    twopt = _as_complex128(twopt, "twopt")
    if ope.ndim != 6:
        raise ValueError("ope 必须具有 (conf,channel,orientation,component,z,t) 六轴")
    if twopt.ndim != 6:
        raise ValueError(
            "twopt 必须具有 (channel,direction,conf,tsep,source,momentum) 六轴")
    nconf, nch, norient, ncomp, nz, nt = ope.shape
    nch2, ndir, nconf2, ndt, nt2, nmom = twopt.shape
    if (nch, norient) != (len(CHANNELS), len(ORIENTATIONS)):
        raise ValueError(
            f"ope channel/orientation 轴必须为 (2,4)，收到 {ope.shape}")
    if (nch2, nconf2, nt2) != (nch, nconf, nt):
        raise ValueError(f"输入 OPE/C2 轴不匹配: {ope.shape}, {twopt.shape}")
    if ncomp <= 0 or nz <= 0 or nt <= 0:
        raise ValueError("ope 的 component/z/time 轴必须非空")
    component_labels = _component_labels_for_count(
        ncomp, component_labels
    )
    tseps = _validate_tseps(tseps, nt)
    if len(tseps) != ndt:
        raise ValueError(
            f"tseps 长度 {len(tseps)} 与 twopt tsep 轴 {ndt} 不一致")
    if nconf < 2 and do_jackknife:
        raise ValueError("jackknife 至少需要两个组态")

    # 输出轴：(channel,orientation,component,direction,z,tsep,insertion,momentum_abs)
    # insertion 轴取 max_tsep+1；所有数组先填 NaN（无效插入位置保持 NaN）。
    max_tsep = max(tseps)
    out_shape = (
        nch, norient, ncomp, ndir, nz, ndt, max_tsep + 1, nmom
    )
    nan_complex = np.full(out_shape, np.nan + 1j * np.nan, dtype=np.complex128)
    c3 = nan_complex.copy()
    ratio = nan_complex.copy()
    jk_mean = nan_complex.copy()
    jk_bias = nan_complex.copy()
    nan_real = np.full(out_shape, np.nan, dtype=np.float64)
    jk_err_real = nan_real.copy()
    jk_err_imag = nan_real.copy()
    jk_samples = (
        np.full(out_shape + (nconf,), np.nan + 1j * np.nan,
                dtype=np.complex128)
        if store_jackknife_samples else None)
    c2_mean = np.empty((nch, ndir, ndt, nmom), dtype=np.complex128)

    source = np.arange(nt)
    # 逐 channel/direction：C2 按 tsep 取切片；分母始终 channel0（nopol）。
    for channel in range(nch):
        for direction in range(ndir):
            c2_by_dt = twopt[channel, direction]
            denominator_by_dt = twopt[0, direction]
            # mean over (conf axis0, source axis2) -> (ndt,nmom)，两 channel 相同。
            c2_mean[channel, direction] = np.mean(
                denominator_by_dt, axis=(0, 2)
            )
            for insertion in range(max_tsep + 1):
                # OPE 时间轴按 (source+insertion) mod Nt 循环移位（相对插入时间）。
                shifted = np.take(
                    ope[:, channel],
                    (source + insertion) % nt,
                    axis=-1,
                )
                # 展平 observable 为 C order (orientation, component, z) 供 estimator。
                flat = shifted.reshape(nconf, norient * ncomp * nz, nt)
                for dt_index, dt in enumerate(tseps):
                    # 只允许 insertion <= dt；其余组合在输出中保持初始 NaN。
                    if insertion > dt:
                        continue
                    result = covariance_ratio_estimator(
                        flat,
                        c2_by_dt[:, dt_index],
                        do_jackknife=do_jackknife,
                        denominator_correlator=denominator_by_dt[:, dt_index],
                        return_jackknife=store_jackknife_samples,
                        denominator_mode=denominator_mode,
                    )
                    if store_jackknife_samples:
                        (c3_one, c2_one, mean_one, bias_one, err_r, err_i,
                         samples_one) = result
                    else:
                        c3_one, c2_one, mean_one, bias_one, err_r, err_i = result
                    # 将 estimator 的 observable 轴 (orient*comp*z) 复原为 3 轴。
                    shape = (norient, ncomp, nz, nmom)
                    target = (
                        channel, slice(None), slice(None), direction,
                        slice(None), dt_index, insertion, slice(None),
                    )
                    c3[target] = c3_one.reshape(shape)
                    # central ratio 在完整复数下逐 observable 除以 c2_one（Nmom,）。
                    central_ratio = c3_one / c2_one[None, :]
                    ratio[target] = central_ratio.reshape(shape)
                    jk_mean[target] = mean_one.reshape(shape)
                    jk_bias[target] = bias_one.reshape(shape)
                    jk_err_real[target] = err_r.reshape(shape)
                    jk_err_imag[target] = err_i.reshape(shape)
                    if store_jackknife_samples:
                        # samples_one 是 (nconf, Nobs, Nmom)；直接 reshape 会把
                        # conf 轴与 observable 轴混在一起，导致下游从样本算出的
                        # “误差”实际上是不同 (z,orientation,component) 格点之间
                        # 的散布。必须先移轴到末尾。
                        jk_samples[target] = np.moveaxis(
                            samples_one, 0, -1).reshape(shape + (nconf,))

    # 有效插入掩码：对应 tsep=dt 的行仅 insertion 0..dt 为 True。
    valid_insertion = np.zeros((ndt, max_tsep + 1), dtype=bool)
    for index, dt in enumerate(tseps):
        valid_insertion[index, :dt + 1] = True
    result = {
        "c3_mean": c3,
        "c2_mean": c2_mean,
        "ratio": ratio,
        "ratio_jackknife_mean": jk_mean,
        "ratio_jackknife_bias_corrected": jk_bias,
        "ratio_jackknife_error_real": jk_err_real,
        "ratio_jackknife_error_imag": jk_err_imag,
        "valid_insertion_mask": valid_insertion,
        "schema": RATIO_SCHEMA,
        "channel_labels": tuple(CHANNELS),
        "z_orientation_labels": tuple(ORIENTATIONS),
        "component_labels": component_labels,
        "direction_labels": tuple(range(ndir)),
        "axes": (
            "channel", "z_orientation", "component", "direction",
            "z", "tsep", "insertion", "momentum_abs",
        ),
        "polarization_for_channel": dict(POLARIZATION_FOR_CHANNEL),
        "denominator_polarization": "nopol",
        "denominator_mode": denominator_mode,
        "do_jackknife": do_jackknife,
        "input_precision": input_precision,
    }
    if store_jackknife_samples:
        result["ratio_jackknife_samples"] = jk_samples
    return result


# 兼容别名：calculate_ratios 与 calculate_gradient_flow_ratios 为同一函数对象。
calculate_ratios = calculate_gradient_flow_ratios


def _reshape_ratio_z_b(array, nz, nb):
    """Restore a flattened ``(z,b)`` observable axis.

    详细说明
    --------
    把基础核心展平的 ``z*b`` observable 轴还原为显式 ``(z,b)`` 两轴。
    Args:
        array: >=8 维数组，形状约定第 4 轴（index 4）为展平的 ``z*nb``；
            典型输入来自 ``calculate_gradient_flow_ratios`` 输出，8 维
            （ratio/c3/均值/偏差/误差）或 9 维（末尾带 nconf 的 samples）。
        nz: z 轴长度（int）；nb: b 轴长度（int）。
    Returns:
        新视图/reshape 后数组：将 axis4 替换为 ``(nz,nb)``，即
        ``values.shape[:4] + (nz,nb) + values.shape[5:]``（8D 输入 -> 9D；
        9D samples -> 10D）。总元素数保持不变；不复制数据（reshape 视图
        在连续时）。
    Raises:
        ValueError: ``values.ndim<8`` 或 ``values.shape[4] != nz*nb``
            （消息含实际 shape 与扁平轴公式）；不校验 nz/nb>0（若乘积
            匹配则可接受，随后可能产生空轴）。
    Notes:
        展平顺序由计算端 C order ``(z,b)`` 保证（z-major b-minor）；本
        函数只按公式还原，不检查数据本身/元数据 b_values（由
        ``calculate_gradient_flow_tmd_ratios`` 在调用本函数前校验）。
    """
    values = np.asarray(array)
    # 输入 ratio 轴序 ... zflat ...；要求 axis4 等于 nz*nb（C order 展平）。
    if values.ndim < 8 or values.shape[4] != nz * nb:
        raise ValueError(
            "内部 ratio 数组必须具有扁平 (z*b) observable 轴，"
            f"收到 {values.shape}")
    # 将 axis4 拆成 (nz, nb)，其余轴保持原顺序（8D->9D，samples 9D->10D）。
    return values.reshape(
        values.shape[:4] + (nz, nb) + values.shape[5:])


def _reshape_ratio_z_bx_by(array, nz, nbx, nby):
    """Restore a flattened ``(z,b_x,b_y)`` observable axis.

    详细说明
    --------
    把基础核心展平的 ``z*bx*by`` observable 轴还原为显式 ``(z,bx,by)``
    三轴。
    Args:
        array: >=8 维数组，axis4 为展平 ``nz*nbx*nby``；典型为
            ``calculate_gradient_flow_ratios`` 输出（8D）或带 nconf 的
            samples（9D）。
        nz, nbx, nby: 三个轴长度（int）；源码只检查乘积相等，不检查正数。
    Returns:
        将 axis4 替换为 ``(nz,nbx,nby)`` 的 reshape 数组：
        ``values.shape[:4] + (nz,nbx,nby) + values.shape[5:]``（8D -> 10D；
        9D samples -> 11D）。不复制。
    Raises:
        ValueError: ndim<8 或 ``values.shape[4] != nz*nbx*nby``（消息注明
            "扁平 (z*bx*by) observable 轴" 与实际 shape）。
    Notes:
        展平顺序与计算端一致为 C order ``z-major, bx-middle, by-minor``
        （metadata ``z_major_bx_middle_by_minor_c_order``）；元数据
        b_x/b_y/directions/transverse_order 由
        ``_validate_tmd_ratio_2d_metadata`` 与 calculate 校验并记录，
        不在本函数内处理。
    """
    values = np.asarray(array)
    # 要求扁平 observable 轴（axis4）长度精确等于 nz*nbx*nby。
    if values.ndim < 8 or values.shape[4] != nz * nbx * nby:
        raise ValueError(
            "内部 ratio 数组必须具有扁平 (z*bx*by) observable 轴，"
            f"收到 {values.shape}")
    # axis4 拆分为 (z, b_x, b_y)，其余轴顺序不变（8D->10D，samples -> 11D）。
    return values.reshape(
        values.shape[:4] + (nz, nbx, nby) + values.shape[5:])


def _validate_tmd_ratio_2d_metadata(
        b_x_values, b_y_values, nbx, nby, z_dir, b_x_dir, b_y_dir,
        transverse_order):
    """Validate explicit 2D displacement and staircase metadata.

    详细说明
    --------
    Args:
        b_x_values, b_y_values: 待校验显式横距标签序列（应可 iterable 成
            长度分别 nbx/nby 的序列）；元素必须为非 bool 的 int/np.integer
            且互不重复，归一化为 tuple[int,...]。
        nbx, nby: 期望的 b_x/b_y 轴长度（int）。
        z_dir, b_x_dir, b_y_dir: 三个空间方向索引（格点 0/1/2），必须为
            非 bool 的 int/np.integer 且三者互不相同（len(set)==3）。
        transverse_order: 横向分量顺序，必须为 ``(0,1)`` 或 ``(1,0)``
            （非 bool int 组成的 2 元 tuple）。
    Returns:
        tuple ``(b_x_values_tuple, b_y_values_tuple, z_dir, b_x_dir,
        b_y_dir, transverse_order)``：所有值归一为 Python int/tuple[int]
        （顺序同输入）。
    Raises:
        ValueError: 序列不可迭代（非 tuple 转换）或长度与 nbx/nby 不符
            （消息 ``f"{name} 长度必须为 {expected}..."``）；元素含 bool
            或非整数（"必须是非布尔整数"）；b_x/b_y 有重复（"不得重复"）；
            三个方向非法/重复（"必须是空间方向 0,1,2"/"z_dir、b_x_dir、
            b_y_dir 必须互不相同"）；transverse_order 非 (0,1)/(1,0)
            （"transverse_order 必须是 (0,1) 或 (1,0)"）。
    Notes:
        该函数只做语法/唯一性/方向范围校验并归一化；不检查 b 值的物理
        符号/范围/顺序（允许负/0/任意整数，格距 a 单位），也不检查
        transverse_order 与实际数组轴顺序（其结果仅作为 metadata 存/校）。
        在 ``calculate_gradient_flow_tmd_ratios_2d`` 与
        ``validate_gradient_flow_tmd_ratio_2d_results`` 中共用。
    """
    # 依次校验 b_x_values / b_y_values：可迭代 -> 长度匹配 -> 非 bool 整数 -> 唯一。
    values = []
    for name, requested, expected in (
            ("b_x_values", b_x_values, nbx),
            ("b_y_values", b_y_values, nby)):
        try:
            normalized = tuple(requested)
        except TypeError as exc:
            raise ValueError(f"{name} 必须是非空整数序列") from exc
        if len(normalized) != expected:
            raise ValueError(
                f"{name} 长度必须为 {expected}，收到 {len(normalized)}")
        if any(isinstance(value, (bool, np.bool_))
               or not isinstance(value, (int, np.integer))
               for value in normalized):
            raise ValueError(f"{name} 必须是非布尔整数")
        normalized = tuple(int(value) for value in normalized)
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{name} 不得重复")
        values.append(normalized)
    # 三个空间方向分别须为 0/1/2 且互异（描述 z 与两横向轴对应格点方向）。
    directions = []
    for name, value in (
            ("z_dir", z_dir), ("b_x_dir", b_x_dir), ("b_y_dir", b_y_dir)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)) or int(value) not in (0, 1, 2):
            raise ValueError(f"{name} 必须是空间方向 0,1,2")
        directions.append(int(value))
    if len(set(directions)) != 3:
        raise ValueError("z_dir、b_x_dir、b_y_dir 必须互不相同")
    # 横向顺序只允许 (0,1) 或 (1,0)（metadata/诊断用，不影响实际 flatten 顺序）。
    try:
        transverse_order = tuple(transverse_order)
    except TypeError as exc:
        raise ValueError(
            "transverse_order 必须是 (0,1) 或 (1,0)") from exc
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in transverse_order):
        raise ValueError("transverse_order 必须含非布尔整数")
    transverse_order = tuple(int(value) for value in transverse_order)
    if transverse_order not in ((0, 1), (1, 0)):
        raise ValueError("transverse_order 必须是 (0,1) 或 (1,0)")
    return (
        values[0], values[1], directions[0], directions[1], directions[2],
        transverse_order,
    )


def calculate_gradient_flow_tmd_ratios(
        ope, twopt, tseps, b_values, do_jackknife=True,
        component_labels=None, store_jackknife_samples=False,
        denominator_mode="complex"):
    """Construct ratio-v2 statistics with explicit ``(z,b)`` observables.

    Args:
        ope: ``(conf,2,4,ncomp,nz,nb,Nt)`` complex TMD OPE.
        twopt: ``(2,ndirection,conf,ntsep,Nt,nmomentum)`` complex C2.
        tseps: separations corresponding to the ``twopt`` tsep axis.
        b_values: explicit transverse displacements in lattice-spacing units,
            one per ``b`` axis entry.

    The OPE ``(z,b)`` axes are flattened in C order for the shared
    observable estimator and restored in every output.  This preserves the
    schema-v2 complex-nopol ratio while making the transverse displacement an
    explicit result axis.

    详细契约（轴、flatten、验证与返回）
    ----------------------------------
    * **输入**：``ope`` 先经 ``_input_complex_precision`` 记录精度，再
      ``_as_complex128`` 要求 ndim==7，轴
      ``(conf, channel=2, z_orientation=4, component, z, b, t)``；
      ``nconf,nch,norient,ncomp,nz,nb,nt`` 均须 >0（否则 ValueError）。
      ``twopt`` 透传给 ``calculate_gradient_flow_ratios``（6D 轴
      ``(channel,direction,conf,tsep,source,momentum)``）。``b_values``：
      必须是可 iterable（TypeError 时 ValueError"非空整数序列"），长度恰
      为 ``nb``，元素为非 bool int/np.integer 且互不重复（保留原顺序；
      不要求排序/非负）。``tseps``、``do_jackknife``、
      ``store_jackknife_samples``、``component_labels``、
      ``denominator_mode`` 原样传给基础核心（校验在其内部发生）。
    * **核心复用**：把 ``ope`` reshape 为
      ``(nconf,nch,norient,ncomp,nz*nb,nt)``（C order: z 在外、b 在内），
      调 ``calculate_gradient_flow_ratios(flattened, twopt, tseps,
      do_jackknife=..., component_labels=..., store_jackknife_samples=...,
      denominator_mode=...)``：基础输出 observable 轴长度 = 展平的
      ``nz*nb``（component 轴仍是独立的 component 轴、未被展平；被
      展平的是基础核心的 z 槽位，用来存放 C order 的 ``(z,b)`` 扁平索引）。
      原样返回基础结果所有键，再逐一 reshape：
      ``c3_mean/ratio/ratio_jackknife_mean/ratio_jackknife_bias_corrected/
      ratio_jackknife_error_real/ratio_jackknife_error_imag`` 用
      ``_reshape_ratio_z_b(..., nz, nb)`` 从 8D 变为 9D；
      ``ratio_jackknife_samples``（若 store）从 9D 变为 10D（末尾保留
      nconf 轴）。``c2_mean`` 不 reshape（仍是 ``(2,ndir,ndt,nmom)``）。
    * **覆盖 metadata**：``schema=TMD_RATIO_SCHEMA``；``axes`` 改为 9 元组
      ``("channel","z_orientation","component","direction","z","b","tsep",
      "insertion","momentum_abs")``；``b_values`` 存归一化 tuple[int]；
      ``b_unit='lattice_spacing_a'``；``observable_flatten_order=
      'z_major_b_minor_c_order'``；``base_schema=RATIO_SCHEMA``；
      ``input_precision`` 重新设置为函数开头计算的标记（会覆盖基础
      结果中的同名字段，值理论上一致）；其余方向/标签/分母/do_jackknife
      等来自基础结果。
    * Returns：上述 dict；核心字段形状为 9D ratio
      ``(2,4,ncomp,ndir,nz,nb,ndt,max_tsep+1,nmom)``（若 store 则 samples
      再追加 ``nconf``）；valid_insertion_mask 仍 ``(ndt,max_tsep+1)``；
      c2_mean 仍 ``(2,ndir,ndt,nmom)``。
    * Raises：ValueError（形状/轴/空维/b_values 校验/底层校验失败）；
      FloatingPointError（底层分母零/非有限）；np.asarray 不可转换错误。
      memory 分配错误由 NumPy 抛出。
    * Notes：本函数不读取文件、不生成新估计量：严格复用基础 ratio-v2
      复数核心，只改变 observable 轴形状与元数据；flatten 顺序必须与
      ``_reshape_ratio_z_b`` 和验证器一致。b_values 单位是格距 a
      （lattice spacing），不是 fm；后续若需 fm 由上层用 a_fm 换算。
    """
    input_precision = _input_complex_precision(ope, twopt)
    array = _as_complex128(ope, "ope")
    if array.ndim != 7:
        raise ValueError(
            "TMD ope 必须具有 "
            "(conf,channel,orientation,component,z,b,t) 七轴，"
            f"收到 {array.shape}")
    nconf, nch, norient, ncomp, nz, nb, nt = array.shape
    if min(nconf, nch, norient, ncomp, nz, nb, nt) <= 0:
        raise ValueError("TMD ope 各轴长度必须为正")
    try:
        b_values = tuple(b_values)
    except TypeError as exc:
        raise ValueError("b_values 必须是非空整数序列") from exc
    if len(b_values) != nb:
        raise ValueError(
            f"b_values 长度必须等于 nb={nb}，收到 {len(b_values)}")
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in b_values):
        raise ValueError("b_values 必须是非布尔整数")
    b_values = tuple(int(value) for value in b_values)
    if len(set(b_values)) != len(b_values):
        raise ValueError("b_values 不得重复")
    # C order 展平 (z,b)：z 在外、b 在内，合并为基础核心的 observable z 槽位。
    flattened = array.reshape(nconf, nch, norient, ncomp, nz * nb, nt)
    result = calculate_gradient_flow_ratios(
        flattened,
        twopt,
        tseps,
        do_jackknife=do_jackknife,
        component_labels=component_labels,
        store_jackknife_samples=store_jackknife_samples,
        denominator_mode=denominator_mode,
    )
    # 把基础输出中合并的 (z*b) 还原为显式 (z,b) 两轴（samples 一并还原）。
    for key in (
            "c3_mean", "ratio", "ratio_jackknife_mean",
            "ratio_jackknife_bias_corrected",
            "ratio_jackknife_error_real",
            "ratio_jackknife_error_imag"):
        result[key] = _reshape_ratio_z_b(result[key], nz, nb)
    if store_jackknife_samples:
        result["ratio_jackknife_samples"] = _reshape_ratio_z_b(
            result["ratio_jackknife_samples"], nz, nb)
    # 覆盖 TMD 专属 schema/axes/b 元数据（其余基础元数据保留）。
    result["schema"] = TMD_RATIO_SCHEMA
    result["axes"] = (
        "channel", "z_orientation", "component", "direction",
        "z", "b", "tsep", "insertion", "momentum_abs",
    )
    result["b_values"] = b_values
    result["b_unit"] = "lattice_spacing_a"
    result["observable_flatten_order"] = "z_major_b_minor_c_order"
    result["base_schema"] = RATIO_SCHEMA
    result["input_precision"] = input_precision
    return result


def calculate_gradient_flow_tmd_ratios_2d(
        ope, twopt, tseps, b_x_values, b_y_values, *,
        z_dir=2, b_x_dir=0, b_y_dir=1, transverse_order=(0, 1),
        do_jackknife=True, component_labels=None,
        store_jackknife_samples=False, denominator_mode="complex"):
    """Construct ratio-v3 statistics with explicit ``(z,b_x,b_y)`` axes.

    详细说明
    --------
    Args（补充）:
        ope: 八轴复数/可复数化数组
            ``(conf, channel=2, z_orientation=4, component, z, b_x, b_y,
            t)``；每个维度长度必须 >0（否则 ValueError，消息包含实际
            shape）。内部先记 ``input_precision`` 再 ``_as_complex128``。
        twopt: 透传基础核心的六轴 C2
            ``(channel,direction,conf,tsep,source,momentum)``（由基础
            ``calculate_gradient_flow_ratios`` 校验）。
        tseps: 透传给基础核心的 tsep 整数列表（顺序对应 twopt 的 tsep
            轴，要求唯一且在 ``[0,Nt)``）。
        b_x_values, b_y_values: 显式横向两方向位移序列，长度分别等于
            ``nbx/nby``、非 bool 互异整数（格距 a 单位，不要求 sort/正）。
            由 ``_validate_tmd_ratio_2d_metadata`` 归一化为 tuple[int]。
        z_dir, b_x_dir, b_y_dir: 三个互异空间方向 0/1/2（默认 z=2,x=0,
            y=1 对应常见 t,z,y,x 轴的格点空间方向命名）；只作为 metadata
            校验/写入，不参与数值 flatten（flatten 固定按数组轴顺序
            ``(z,b_x,b_y)`` C order）。
        transverse_order: ``(0,1)`` 或 ``(1,0)``（默认 (0,1)），同样仅
            metadata 校验/存储。
        do_jackknife, component_labels, store_jackknife_samples,
        denominator_mode: 原样传给基础核心，语义同
            ``calculate_gradient_flow_ratios``。
    Returns:
        dict：基础核心全部键，其中 c3_mean/ratio/jackknife 均值/偏差/
        误差经 ``_reshape_ratio_z_bx_by(..., nz, nbx, nby)`` 从 8D 变
        10D，axis4-6 为 ``(z,b_x,b_y)``；ratio
        ``(2,4,ncomp,ndir,nz,nbx,nby,ndt,ins,nmom)``；若
        ``store_jackknife_samples`` 则 ``ratio_jackknife_samples`` 为
        11D（末尾追加 nconf）；c2_mean 保持 ``(2,ndir,ndt,nmom)``；
        valid_insertion_mask 保持 ``(ndt,ins)``。
        Metadata：``schema='gradient_flow_gluon_tmd_ratio_2d_v3'``；``axes``
        10 元组 ``("channel","z_orientation","component","direction","z",
        "b_x","b_y","tsep","insertion","momentum_abs")``；保存归一化后的
        ``b_x_values``/``b_y_values``/``z_dir``/``b_x_dir``/``b_y_dir``/
        ``transverse_order``；``b_unit='lattice_spacing_a'``；
        ``observable_flatten_order='z_major_bx_middle_by_minor_c_order'``；
        ``base_schema=RATIO_SCHEMA``；``input_precision`` 重算写入。
    Raises:
        ValueError: ope 非 8 维、任一轴长度为 0、metadata 校验失败、
            基础核心校验失败（twopt/tseps/labels 等）；不可转换值转换
            错误由 np.asarray 抛。
        FloatingPointError: 基础核心分母为零/非有限。
    Notes:
        * 数值算法仍是基础核心的一次调用：把 ``(z,b_x,b_y)`` 以 C order
          展平成 ``nz*nbx*nby``（z 最外、b_y 最内）赋给基础函数 observable
          轴的 z 槽位；因此计算本身与显式 2D 标签无关，但 metadata 与
          校验器用 b_x/b_y/directions/order 强制描述一致。
        * 不修改输入，不写文件/图；结果需交给
          ``validate_gradient_flow_tmd_ratio_2d_results`` 校验。
    """
    input_precision = _input_complex_precision(ope, twopt)
    array = _as_complex128(ope, "ope")
    if array.ndim != 8:
        raise ValueError(
            "2D TMD ope 必须具有 "
            "(conf,channel,orientation,component,z,b_x,b_y,t) 八轴，"
            f"收到 {array.shape}")
    nconf, nch, norient, ncomp, nz, nbx, nby, nt = array.shape
    if min(nconf, nch, norient, ncomp, nz, nbx, nby, nt) <= 0:
        raise ValueError("2D TMD ope 各轴长度必须为正")
    # 校验并归一化 2D 横距/方向/顺序 metadata。
    b_x_values, b_y_values, z_dir, b_x_dir, b_y_dir, transverse_order = (
        _validate_tmd_ratio_2d_metadata(
            b_x_values, b_y_values, nbx, nby,
            z_dir, b_x_dir, b_y_dir, transverse_order)
    )
    # C order 展平 (z,b_x,b_y)（z 最外、b_y 最内）交给同一基础核心。
    flattened = array.reshape(
        nconf, nch, norient, ncomp, nz * nbx * nby, nt)
    result = calculate_gradient_flow_ratios(
        flattened,
        twopt,
        tseps,
        do_jackknife=do_jackknife,
        component_labels=component_labels,
        store_jackknife_samples=store_jackknife_samples,
        denominator_mode=denominator_mode,
    )
    # 将扁平 observable 轴还原为 (z,b_x,b_y) 三轴（samples 同步还原）。
    for key in (
            "c3_mean", "ratio", "ratio_jackknife_mean",
            "ratio_jackknife_bias_corrected",
            "ratio_jackknife_error_real",
            "ratio_jackknife_error_imag"):
        result[key] = _reshape_ratio_z_bx_by(
            result[key], nz, nbx, nby)
    if store_jackknife_samples:
        result["ratio_jackknife_samples"] = _reshape_ratio_z_bx_by(
            result["ratio_jackknife_samples"], nz, nbx, nby)
    # 写入 ratio-v3 schema、10 轴名与 2D 元数据（flatten 顺序标注）。
    result["schema"] = TMD_RATIO_2D_SCHEMA
    result["axes"] = (
        "channel", "z_orientation", "component", "direction",
        "z", "b_x", "b_y", "tsep", "insertion", "momentum_abs",
    )
    result["b_x_values"] = b_x_values
    result["b_y_values"] = b_y_values
    result["b_x_dir"] = b_x_dir
    result["b_y_dir"] = b_y_dir
    result["z_dir"] = z_dir
    result["transverse_order"] = transverse_order
    result["b_unit"] = "lattice_spacing_a"
    result["observable_flatten_order"] = (
        "z_major_bx_middle_by_minor_c_order")
    result["base_schema"] = RATIO_SCHEMA
    result["input_precision"] = input_precision
    return result


def calculate_gradient_flow_tmd_ratios_from_configurations(
        ope_by_conf, twopt_by_conf, conf_ids, b_values, tseps,
        do_jackknife=True, component_labels=None,
        store_jackknife_samples=False, denominator_mode="complex"):
    """Stack source-resolved configuration inputs in an explicit shared order.

    Each OPE entry has shape
    ``(2,4,component,z,b,t)`` and each C2 entry has shape
    ``(2,direction,tsep,source,momentum)``.  The source axis must be retained;
    source-averaged ``(t,)`` inputs are rejected instead of being broadcast.

    详细契约
    --------
    * **conf_ids 校验**：必须可 tuple 化（TypeError→ValueError"必须是
      配置 ID 序列"）、非空（"不得为空"）、每个元素为非 bool int/
      np.integer（"必须是非布尔整数"）、互不重复（"不得重复"）；顺序
      保留（stack 顺序即 conf_ids 顺序，不排序）。
    * **逐组态输入校验**：
      - 每个 ``conf_id`` 必须同时存在于 ``ope_by_conf`` 与
        ``twopt_by_conf``（否则 ValueError 缺 OPE/C2 消息）。
      - ``ope=np.asarray(ope_by_conf[cid])`` 必须 ndim==6，轴
        ``(channel,orientation,component,z,b,t)``（不含 conf 轴）；
        ``twopt=np.asarray(twopt_by_conf[cid])`` 必须 ndim==5，轴
        ``(channel,direction,tsep,source,momentum)``。
      - 每次取 ``conf_nt=int(ope.shape[-1])``；要求 >0 且
        ``twopt.shape[3]==conf_nt``（source 轴长度必须与 OPE t 轴一致；
        拒绝 source 平均/缺 source 输入）。
      - 所有组态的 ``ope.shape``/``twopt.shape`` 必须完全一致，否则
        ValueError（消息带 conf_id 与期望/实际 shape）；首次记录
        ``nt/ope_shape/twopt_shape``。
    * **堆叠与调用**：``np.stack(ope_samples)`` 得
      ``(nconf,2,4,ncomp,nz,nb,nt)``；``np.stack(twopt_samples,axis=2)``
      把 conf 轴插入到 twopt 的 axis2，得
      ``(2,ndir,nconf,ndt,nt,nmom)``（与基础核心期望完全匹配）。调用
      ``calculate_gradient_flow_tmd_ratios(..., tseps, b_values,
      do_jackknife=..., component_labels=..., store_jackknife_samples=...,
      denominator_mode=...)``，结果直接继承其全部字段/数组/形状；再
      追加审计字段（见 Returns）。
    * Returns（在原 TMD ratio-v2 dict 上追加）：
      ``conf_ids``：归一化 ``tuple[int]``；
      ``source_resolved_c2=True``；
      ``c2_source_length``：int（所有 conf 共同的时间/source 长度 nt）；
      ``input_index_schema='explicit_source_resolved_configuration_order'``；
      ``input_index_sha256``：``sha256(np.asarray(ids,dtype='<i8')
      .tobytes(order='C')).hexdigest()``（对 conf_ids 的确定性审计哈希）；
      ``resampling_kind='delete_one_jackknife'`` 若 result['do_jackknife']
      为真，否则 ``'central_only'``。
    * Raises：ValueError（conf_ids/缺键/ndim/shape/source 长度校验）；
      FloatingPointError/ValueError 来自底层 calculate/estimator；注意
      底层 estimator 始终要求 nconf>=2，因此只有一个 conf 时即使
      do_jackknife=False 也会在计算阶段报错（入口未额外拦截，但结构上
      需要 >=2 组态）。
    * Notes：不修改输入字典/数组；不重新排序 conf_ids；不生成第二套
      估计量，仅做显式顺序堆叠+source 分辨校验+审计 metadata；不写盘。
    """
    # conf_ids 校验：非空、无 bool 整数、唯一，并保留给定顺序（不排序）。
    try:
        ids = tuple(conf_ids)
    except TypeError as exc:
        raise ValueError("conf_ids 必须是配置 ID 序列") from exc
    if not ids:
        raise ValueError("conf_ids 不得为空")
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in ids):
        raise ValueError("conf_ids 必须是非布尔整数")
    ids = tuple(int(value) for value in ids)
    if len(set(ids)) != len(ids):
        raise ValueError("conf_ids 不得重复")

    ope_samples = []
    twopt_samples = []
    ope_shape = None
    twopt_shape = None
    nt = None
    for conf_id in ids:
        if conf_id not in ope_by_conf:
            raise ValueError(f"conf_ids 中的配置缺少 OPE: {conf_id}")
        if conf_id not in twopt_by_conf:
            raise ValueError(f"conf_ids 中的配置缺少 C2: {conf_id}")
        ope = np.asarray(ope_by_conf[conf_id])
        twopt = np.asarray(twopt_by_conf[conf_id])
        # 单组态 OPE 必须保留 source/time 轴：6D (ch,orient,comp,z,b,t)。
        if ope.ndim != 6:
            raise ValueError(
                "每组态 OPE 必须具有 (channel,orientation,component,z,b,t) "
                f"六轴，conf={conf_id} 收到 {ope.shape}")
        # 单组态 C2 必须 source-resolved：5D (ch,dir,tsep,source,mom)。
        if twopt.ndim != 5:
            raise ValueError(
                "source-resolved C2 必须具有 "
                "(channel,direction,tsep,source,momentum) 五轴，"
                f"conf={conf_id} 收到 {twopt.shape}")
        conf_nt = int(ope.shape[-1])
        if conf_nt <= 0 or twopt.shape[3] != conf_nt:
            raise ValueError(
                "source-resolved C2 的 source 轴必须与 OPE 时间轴一致，"
                f"conf={conf_id} 收到 source={twopt.shape[3]}, t={conf_nt}")
        if nt is None:
            nt = conf_nt
            ope_shape = ope.shape
            twopt_shape = twopt.shape
        elif ope.shape != ope_shape or twopt.shape != twopt_shape:
            raise ValueError(
                "所有组态的 OPE/C2 shape 必须一致，"
                f"conf={conf_id} 收到 {ope.shape}/{twopt.shape}，"
                f"期望 {ope_shape}/{twopt_shape}")
        ope_samples.append(ope)
        twopt_samples.append(twopt)

    # stack 顺序=conf_ids 顺序；twopt 的 conf 轴插在 axis2 以匹配 6D 期望。
    result = calculate_gradient_flow_tmd_ratios(
        np.stack(ope_samples),
        np.stack(twopt_samples, axis=2),
        tseps,
        b_values,
        do_jackknife=do_jackknife,
        component_labels=component_labels,
        store_jackknife_samples=store_jackknife_samples,
        denominator_mode=denominator_mode,
    )
    # 审计元数据：conf_ids 顺序哈希 + source 长度 + resampling_kind。
    index_bytes = np.asarray(ids, dtype='<i8').tobytes(order='C')
    result["conf_ids"] = ids
    result["source_resolved_c2"] = True
    result["c2_source_length"] = nt
    result["input_index_schema"] = (
        "explicit_source_resolved_configuration_order")
    result["input_index_sha256"] = hashlib.sha256(index_bytes).hexdigest()
    result["resampling_kind"] = (
        "delete_one_jackknife" if result["do_jackknife"] else "central_only")
    return result


def calculate_gradient_flow_tmd_ratios_2d_from_configurations(
        ope_by_conf, twopt_by_conf, conf_ids, b_x_values, b_y_values,
        tseps, *, z_dir=2, b_x_dir=0, b_y_dir=1,
        transverse_order=(0, 1), do_jackknife=True,
        component_labels=None, store_jackknife_samples=False,
        denominator_mode="complex"):
    """Stack source-resolved inputs for two-component transverse ratios.

    详细说明
    --------
    Args（补充）:
        ope_by_conf: 字典 ``{conf_id: array}``；每项必须 7 维
            ``(channel=2, orientation=4, component, z, b_x, b_y, t)``（不含
            conf 轴）；非 7 维 ValueError。
        twopt_by_conf: 字典 ``{conf_id: array}``；每项必须 5 维
            ``(channel=2, direction, tsep, source, momentum)``；source 轴
            (axis3) 长度必须等于 OPE 的 t 轴长度且 >0；所有组态形状必须
            一致。
        conf_ids: 非空、无重复、非 bool 整数序列；保留给定顺序。
        b_x_values/b_y_values/tseps: 透传给
            ``calculate_gradient_flow_tmd_ratios_2d``；b 元数据及 tsep 在
            其内部校验。
        z_dir/b_x_dir/b_y_dir/transverse_order: 关键字专用 metadata，透传
            并校验（方向互异 0/1/2、order (0,1)/(1,0)）。
        do_jackknife/component_labels/store_jackknife_samples/
        denominator_mode: 透传基础核心。
    Returns:
        同 ``calculate_gradient_flow_tmd_ratios_2d`` 的 dict（ratio 10D，
        samples 若保存则 11D，schema=v3，axes 10 元组等），并追加审计
        字段：``conf_ids``（tuple[int]）、``source_resolved_c2=True``、
        ``input_index_schema='explicit_source_resolved_configuration_order'``、
        ``input_index_sha256=sha256(<i8 conf_ids C order)``、
        ``resampling_kind='delete_one_jackknife'` 或 ``'central_only'``
        （取决于 result['do_jackknife']）。
    Raises:
        ValueError: conf_ids 非法/空/重复；缺 OPE 或 C2；per-conf ndim !=
            7/5；source 轴长度与 OPE t 轴不等或 <=0；不同 conf shape
            不一致；底层 metadata/核心校验失败。
        FloatingPointError: 底层分母零/非有限。
        np.asarray 转换错误按 NumPy 抛出。
    Notes:
        堆叠方式：``np.stack(ope_samples)`` 得
        ``(nconf,2,4,ncomp,nz,nbx,nby,nt)``；``np.stack(twopt_samples,
        axis=2)`` 得 ``(2,ndir,nconf,ndt,nt,nmom)``；调用 2D calculate。
        source 轴必须保留（拒绝 source 平均），与 TMD 1D 版一致；只做
        顺序堆叠/形状校验/审计元数据，不改变数值语义，不写文件。
    """
    # 同 1D 版本：校验 conf_ids 非空唯一、保留顺序。
    try:
        ids = tuple(conf_ids)
    except TypeError as exc:
        raise ValueError("conf_ids 必须是配置 ID 序列") from exc
    if not ids:
        raise ValueError("conf_ids 不得为空")
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in ids):
        raise ValueError("conf_ids 必须是非布尔整数")
    ids = tuple(int(value) for value in ids)
    if len(set(ids)) != len(ids):
        raise ValueError("conf_ids 不得重复")

    ope_samples = []
    twopt_samples = []
    ope_shape = None
    twopt_shape = None
    nt = None
    for conf_id in ids:
        if conf_id not in ope_by_conf:
            raise ValueError(f"conf_ids 中的配置缺少 OPE: {conf_id}")
        if conf_id not in twopt_by_conf:
            raise ValueError(f"conf_ids 中的配置缺少 C2: {conf_id}")
        ope = np.asarray(ope_by_conf[conf_id])
        twopt = np.asarray(twopt_by_conf[conf_id])
        # 单组态 2D OPE 必须 7D (ch,orient,comp,z,bx,by,t)，含源时轴。
        if ope.ndim != 7:
            raise ValueError(
                "每组态 2D OPE 必须具有 "
                "(channel,orientation,component,z,b_x,b_y,t) 七轴，"
                f"conf={conf_id} 收到 {ope.shape}")
        if twopt.ndim != 5:
            raise ValueError(
                "source-resolved C2 必须具有 "
                "(channel,direction,tsep,source,momentum) 五轴，"
                f"conf={conf_id} 收到 {twopt.shape}")
        conf_nt = int(ope.shape[-1])
        if conf_nt <= 0 or twopt.shape[3] != conf_nt:
            raise ValueError(
                "source-resolved C2 的 source 轴必须与 OPE 时间轴一致，"
                f"conf={conf_id} 收到 source={twopt.shape[3]}, t={conf_nt}")
        if nt is None:
            nt = conf_nt
            ope_shape = ope.shape
            twopt_shape = twopt.shape
        elif ope.shape != ope_shape or twopt.shape != twopt_shape:
            raise ValueError(
                "所有组态的 2D OPE/C2 shape 必须一致，"
                f"conf={conf_id} 收到 {ope.shape}/{twopt.shape}，"
                f"期望 {ope_shape}/{twopt_shape}")
        ope_samples.append(ope)
        twopt_samples.append(twopt)

    # stack 顺序=conf_ids 顺序；twopt conf 轴插 axis2；透传 2D metadata。
    result = calculate_gradient_flow_tmd_ratios_2d(
        np.stack(ope_samples),
        np.stack(twopt_samples, axis=2),
        tseps,
        b_x_values,
        b_y_values,
        z_dir=z_dir,
        b_x_dir=b_x_dir,
        b_y_dir=b_y_dir,
        transverse_order=transverse_order,
        do_jackknife=do_jackknife,
        component_labels=component_labels,
        store_jackknife_samples=store_jackknife_samples,
        denominator_mode=denominator_mode,
    )
    # 与 1D 封装相同的审计元数据（hash 基于同一个 conf_ids 顺序）。
    index_bytes = np.asarray(ids, dtype='<i8').tobytes(order='C')
    result["conf_ids"] = ids
    result["source_resolved_c2"] = True
    result["c2_source_length"] = nt
    result["input_index_schema"] = (
        "explicit_source_resolved_configuration_order")
    result["input_index_sha256"] = hashlib.sha256(index_bytes).hexdigest()
    result["resampling_kind"] = (
        "delete_one_jackknife" if result["do_jackknife"] else "central_only")
    return result


def validate_gradient_flow_tmd_ratio_results(results, *, nconf=None):
    """Validate finite-``b`` ratio-v2 axes and all scalar invariants.

    详细校验步骤（全部通过返回 True，否则 ValueError）
    --------------------------------------------------
    1. ``ratio=np.asarray(results["ratio"])`` 必须 ndim==9 且前两轴恰为
       ``(2,4)``；``nz=shape[4]``、``nb=shape[5]``。
    2. 复制 ``results`` 为局部 dict 并**展平**回基础 8D 视图以复用
       ``validate_gradient_flow_ratio_results``：
       对 ``c3_mean``、``ratio``、``ratio_jackknife_mean``、
       ``ratio_jackknife_bias_corrected``、``ratio_jackknife_error_real``、
       ``ratio_jackknife_error_imag`` 要求各自 shape 与 ratio 相同，并
       reshape 为 ``shape[:4]+(nz*nb,)+shape[6:]``（9D->8D：合并 z,b
       为展平 observable 轴）；若存在 ``ratio_jackknife_samples``，要求
       shape==ratio.shape+(last,)，并 reshape 为
       ``shape[:4]+(nz*nb,)+shape[6:]``（10D->9D，保留末尾 nconf）。
       设置 flattened schema=RATIO_SCHEMA、axes=基础 8 元组，然后调用
       ``validate_gradient_flow_ratio_results(flattened, nconf=nconf)``
       （会校验 dtype/形状/c2/valid_mask/中心关系/jackknife 有限性与
       NaN 填充/orientation 恒等式/odd z=0 等，异常向上传播）。
    3. TMD metadata 检查：``results.get("schema")==TMD_RATIO_SCHEMA``；
       ``axes`` 等于 9 元组
       ``("channel","z_orientation","component","direction","z","b",
       "tsep","insertion","momentum_abs")``；``b_values`` 可 tuple 且
       len==nb，元素为非 bool int/np.integer 且互不重复；``b_unit==
       'lattice_spacing_a'``；``observable_flatten_order==
       'z_major_b_minor_c_order'``；``base_schema==RATIO_SCHEMA``。
    4. 跨组态审计字段（可选但必须全有或全无）：检查
       ``("conf_ids","source_resolved_c2","c2_source_length",
       "input_index_schema","input_index_sha256","resampling_kind")``
       的存在性；若任一存在要求全部存在；若有则验证：
       conf_ids 非空、非 bool 整数、不重复；若 ``nconf is not None`` 则
       len(conf_ids)==nconf；``source_resolved_c2 is True``；
       c2_source_length 非 bool 正整数；input_index_schema 恰为
       'explicit_source_resolved_configuration_order'；
       input_index_sha256 等于对 conf_ids（<i8 C order）的 sha256；
       resampling_kind 等于 ``'delete_one_jackknife'``（do_jackknife 真）
       或 ``'central_only'``（假），其中 do_jackknife 取
       ``bool(results["do_jackknife"])``（若键缺失会先由基础校验/
       KeyError 暴露）。
    5. 恒等式：``valid=np.asarray(results["valid_insertion_mask"])``；
       取 ``odd=ORIENTATIONS.index("odd_difference")``；
       ``odd_z0=ratio[1,odd,:,:,0,:,:,:,:]``（helicity channel、odd
       orientation、全部 component/direction/b、z=0、全部 tsep/insertion/
       momentum，共 6D）；用
       ``valid[None,None,:,:,None]`` 广播出有效 (tsep,insertion) 掩码，
       检查 ``np.allclose(odd_z0[odd_valid],0.0, rtol=5e-12, atol=1e-10,
       equal_nan=True)`` 为真，否则 ValueError("TMD helicity odd z=0
       恒等式失败")。最后要求 ``np.isfinite(ratio[expanded_valid]).all()``
       （展开 mask 需用 valid 的 9D 广播 ``[None]*6+[slice,:,:,None]``）
       否则 ValueError("TMD ratio 有效插入含非有限值")。
    Args/Returns/Raises 概要:
        ``results``: 来自 ``calculate_gradient_flow_tmd_ratios`` 的结果 dict
        （numpy 数组/元数据）；``nconf``: 可选期望组态数（>=2 且与
        samples/conf_ids 一致）。成功返回 ``True``；任何字段/形状/dtype/
        元数据/恒等式不满足抛 ``ValueError``（含具体字段说明）。
    Notes:
        不修改传入 results（局部 flatten 副本）；校验强度大于基础层之处
        在于 b 轴元数据与 TMD 专有的 odd z=0 检查；基础层会按
        component_labels 决定是否执行 orientation 线性恒等式（标准
        6 分量 labels 时会执行）。``b_values`` 只检查整数/唯一，不查范围。
    """
    ratio = np.asarray(results["ratio"])
    if ratio.ndim != 9 or ratio.shape[0:2] != (2, 4):
        raise ValueError(
            "TMD ratio 必须为 "
            "(channel=2,orientation=4,component,direction,z,b,tsep,"
            f"insertion,momentum) 九轴数组，收到 {ratio.shape}"
        )
    nz, nb = int(ratio.shape[4]), int(ratio.shape[5])
    # 构造基础 8D 视图：合并 (z,b) 轴以复用基础验证器；原 results 不改。
    flattened = dict(results)
    for key in (
            "c3_mean", "ratio", "ratio_jackknife_mean",
            "ratio_jackknife_bias_corrected",
            "ratio_jackknife_error_real",
            "ratio_jackknife_error_imag"):
        values = np.asarray(results[key])
        if values.shape != ratio.shape:
            raise ValueError(f"{key} 与 TMD ratio shape 不一致")
        flattened[key] = values.reshape(
            values.shape[:4] + (nz * nb,) + values.shape[6:])
    if "ratio_jackknife_samples" in results:
        values = np.asarray(results["ratio_jackknife_samples"])
        if values.shape != ratio.shape + (values.shape[-1],):
            raise ValueError(
                "ratio_jackknife_samples 与 TMD ratio shape 不一致")
        flattened["ratio_jackknife_samples"] = values.reshape(
            values.shape[:4] + (nz * nb,) + values.shape[6:])
    # 基础校验：形状/dtype/c2/中心关系/jackknife 填充/orientation 恒等式。
    flattened["schema"] = RATIO_SCHEMA
    flattened["axes"] = (
        "channel", "z_orientation", "component", "direction",
        "z", "tsep", "insertion", "momentum_abs",
    )
    validate_gradient_flow_ratio_results(flattened, nconf=nconf)

    if results.get("schema") != TMD_RATIO_SCHEMA:
        raise ValueError("TMD ratio schema 不一致")
    expected_axes = (
        "channel", "z_orientation", "component", "direction",
        "z", "b", "tsep", "insertion", "momentum_abs",
    )
    if tuple(results.get("axes", ())) != expected_axes:
        raise ValueError("TMD ratio axes 不一致")
    b_values = tuple(results.get("b_values", ()))
    if len(b_values) != nb:
        raise ValueError("b_values 与 TMD b 轴不一致")
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           for value in b_values):
        raise ValueError("b_values 必须是非布尔整数")
    if len(set(b_values)) != len(b_values):
        raise ValueError("b_values 不得重复")
    if results.get("b_unit") != "lattice_spacing_a":
        raise ValueError("b_unit 必须为 lattice_spacing_a")
    if results.get("observable_flatten_order") != "z_major_b_minor_c_order":
        raise ValueError("TMD observable flatten order 不一致")
    if results.get("base_schema") != RATIO_SCHEMA:
        raise ValueError("TMD base schema 不一致")
    do_jackknife = bool(results["do_jackknife"])

    # 跨组态审计字段要么全部存在并验证，要么全部不存在（all-or-none）。
    integration_fields = (
        "conf_ids", "source_resolved_c2", "c2_source_length",
        "input_index_schema", "input_index_sha256", "resampling_kind",
    )
    present = tuple(name in results for name in integration_fields)
    if any(present):
        if not all(present):
            raise ValueError(
                "跨组态 ratio metadata 不完整: "
                + ", ".join(
                    name for name, exists in zip(integration_fields, present)
                    if not exists
                ))
        conf_ids = tuple(results["conf_ids"])
        if not conf_ids:
            raise ValueError("跨组态 conf_ids 不得为空")
        if any(isinstance(value, (bool, np.bool_))
               or not isinstance(value, (int, np.integer))
               for value in conf_ids):
            raise ValueError("跨组态 conf_ids 必须是非布尔整数")
        conf_ids = tuple(int(value) for value in conf_ids)
        if len(set(conf_ids)) != len(conf_ids):
            raise ValueError("跨组态 conf_ids 不得重复")
        if nconf is not None and len(conf_ids) != int(nconf):
            raise ValueError("conf_ids 长度与 nconf 不一致")
        if results.get("source_resolved_c2") is not True:
            raise ValueError("跨组态计算必须声明 source-resolved C2")
        source_length = results.get("c2_source_length")
        if (isinstance(source_length, (bool, np.bool_))
                or not isinstance(source_length, (int, np.integer))
                or int(source_length) <= 0):
            raise ValueError("c2_source_length 必须是正整数")
        if results.get("input_index_schema") != (
                "explicit_source_resolved_configuration_order"):
            raise ValueError("跨组态 input_index_schema 不一致")
        expected_index_hash = hashlib.sha256(
            np.asarray(conf_ids, dtype='<i8').tobytes(order='C')
        ).hexdigest()
        if results.get("input_index_sha256") != expected_index_hash:
            raise ValueError("跨组态 input_index_sha256 不一致")
        expected_resampling = (
            "delete_one_jackknife" if do_jackknife else "central_only")
        if results.get("resampling_kind") != expected_resampling:
            raise ValueError("跨组态 resampling_kind 与 do_jackknife 不一致")

    # 有效插入掩码广播到 9D；检查 helicity odd z=0 恒等式与有效位置有限性。
    valid = np.asarray(results["valid_insertion_mask"])
    expanded_valid = np.broadcast_to(
        valid[None, None, None, None, None, None, :, :, None],
        ratio.shape,
    )
    odd = ORIENTATIONS.index("odd_difference")
    odd_z0 = ratio[1, odd, :, :, 0, :, :, :, :]
    odd_valid = np.broadcast_to(
        valid[None, None, :, :, None], odd_z0.shape)
    kw = {"rtol": 5e-12, "atol": 1e-10, "equal_nan": True}
    # 注意：TMD 层 odd_z0 也强制 tolerances（不随 input_precision 放宽）。
    if not np.allclose(odd_z0[odd_valid], 0.0, **kw):
        raise ValueError("TMD helicity odd z=0 恒等式失败")
    if not np.isfinite(ratio[expanded_valid]).all():
        raise ValueError("TMD ratio 有效插入含非有限值")
    return True


def validate_gradient_flow_tmd_ratio_2d_results(results, *, nconf=None):
    """Validate ratio-v3 two-component transverse axes and metadata.

    详细校验步骤（通过返回 True，否则 ValueError）
    ----------------------------------------------
    1. ``ratio=np.asarray(results["ratio"])`` 必须 ndim==10 且前两轴恰为
       ``(2,4)``；``nz=shape[4], nbx=shape[5], nby=shape[6]``。
    2. 把 2D 结果**展平 + 加哑 b 轴**以复用 TMD v2 校验器：
       对 ``c3_mean/ratio/ratio_jackknife_mean/ratio_jackknife_bias_corrected/
       ratio_jackknife_error_real/ratio_jackknife_error_imag`` 要求 shape
       与 ratio 相同，并 reshape 为 ``shape[:4]+(nz*nbx*nby, 1)+
       shape[7:]``（把 z,b_x,b_y 合并到 axis4、axis5 置 1，得到 9D
       (ch,orient,comp,dir,zflat,dummy_b,tsep,ins,mom)）；若存在
       ``ratio_jackknife_samples``，要求 shape==ratio.shape+(last,)，并
       reshape 为 ``shape[:4]+(nz*nbx*nby,1)+shape[7:]``（10D->10D 的
       TMD samples 形状，末尾 nconf 保留）。
       设置 flattened schema=TMD_RATIO_SCHEMA、axes=9D 基础 TMD 轴元组、
       b_values=(0,)、b_unit='lattice_spacing_a'、
       observable_flatten_order='z_major_b_minor_c_order'，然后调用
       ``validate_gradient_flow_tmd_ratio_results(flattened, nconf=nconf)``
       （其内部再调用基础校验器；异常向上传播）。
    3. 2D metadata 检查：
       ``results.get("schema")==TMD_RATIO_2D_SCHEMA``；``axes`` 恰为 10
       元组 ``("channel","z_orientation","component","direction","z",
       "b_x","b_y","tsep","insertion","momentum_abs")``；调用
       ``_validate_tmd_ratio_2d_metadata(results.get("b_x_values",()),
       results.get("b_y_values",()), nbx, nby, results.get("z_dir"),
       results.get("b_x_dir"), results.get("b_y_dir"),
       results.get("transverse_order"))``，并逐项检查规范化返回值与结果
       中原始字段一致：b_x_values、b_y_values、z_dir、b_x_dir、b_y_dir、
       transverse_order（后两者分别与 tuple 比较）；``b_unit==
       'lattice_spacing_a'``；
       ``observable_flatten_order=='z_major_bx_middle_by_minor_c_order'``。
    4. 恒等式：``valid=np.asarray(results["valid_insertion_mask"])``；
       ``odd=ORIENTATIONS.index("odd_difference")``；
       ``odd_z0=ratio[1,odd,:,:,0,:,:,:,:,:]``（helicity/odd/全部
       component,direction,bx,by,z=0,tsep,ins,mom，共 7D）；
       ``odd_valid=np.broadcast_to(valid[None,None,None,None,:,:,None],
       odd_z0.shape)``（掩码对齐 tsep,insertion 轴）；要求
       ``np.allclose(odd_z0[odd_valid], 0.0, rtol=5e-12, atol=1e-10,
       equal_nan=True)`` 否则 ValueError("2D TMD helicity odd z=0 恒等式
       失败")。有效 insertion 的有限性已由被复用的 TMD v2/基础校验在
       flattened 视图上检查。
    Args/Returns/Raises:
        ``results`` 为 ``calculate_gradient_flow_tmd_ratios_2d`` 的 dict；
        ``nconf`` 可选期望组态数。成功返回 ``True``，任何 schema/轴/
        metadata/形状/dtype/恒等式问题抛 ``ValueError``。
    Notes:
        只做校验不修改结果；注意 2D 校验复用 TMD 校验时哑 b 轴 size=1，
        因此基础层对``扁平 (z*b)``的 odd z=0 检查只覆盖展平 index 0
        （z=0,bx=0,by=0），2D 自身随后用 7D 形式检查全部 bx/by 的 z=0
        有效点（这是源码两层检查的实际语义）；b 值/方向约束在 2D 层校验。
    """
    ratio = np.asarray(results["ratio"])
    if ratio.ndim != 10 or ratio.shape[0:2] != (2, 4):
        raise ValueError(
            "2D TMD ratio 必须为 "
            "(channel=2,orientation=4,component,direction,z,b_x,b_y,"
            f"tsep,insertion,momentum) 十轴数组，收到 {ratio.shape}")
    nz, nbx, nby = (
        int(ratio.shape[4]), int(ratio.shape[5]), int(ratio.shape[6]))
    # 将 (z,bx,by) 合并到 axis4、axis5 填哑 b=1，构造 9D TMD 视图复用校验。
    flattened = dict(results)
    for key in (
            "c3_mean", "ratio", "ratio_jackknife_mean",
            "ratio_jackknife_bias_corrected",
            "ratio_jackknife_error_real",
            "ratio_jackknife_error_imag"):
        values = np.asarray(results[key])
        if values.shape != ratio.shape:
            raise ValueError(f"{key} 与 2D TMD ratio shape 不一致")
        flattened[key] = values.reshape(
            values.shape[:4] + (nz * nbx * nby, 1) + values.shape[7:])
    if "ratio_jackknife_samples" in results:
        values = np.asarray(results["ratio_jackknife_samples"])
        if values.shape != ratio.shape + (values.shape[-1],):
            raise ValueError(
                "ratio_jackknife_samples 与 2D ratio shape 不一致")
        flattened["ratio_jackknife_samples"] = values.reshape(
            values.shape[:4] + (nz * nbx * nby, 1) + values.shape[7:])
    flattened["schema"] = TMD_RATIO_SCHEMA
    flattened["axes"] = (
        "channel", "z_orientation", "component", "direction",
        "z", "b", "tsep", "insertion", "momentum_abs",
    )
    flattened["b_values"] = (0,)
    flattened["b_unit"] = "lattice_spacing_a"
    flattened["observable_flatten_order"] = "z_major_b_minor_c_order"
    validate_gradient_flow_tmd_ratio_results(flattened, nconf=nconf)

    if results.get("schema") != TMD_RATIO_2D_SCHEMA:
        raise ValueError("2D TMD ratio schema 不一致")
    expected_axes = (
        "channel", "z_orientation", "component", "direction",
        "z", "b_x", "b_y", "tsep", "insertion", "momentum_abs",
    )
    if tuple(results.get("axes", ())) != expected_axes:
        raise ValueError("2D TMD ratio axes 不一致")
    validated = _validate_tmd_ratio_2d_metadata(
        results.get("b_x_values", ()), results.get("b_y_values", ()),
        nbx, nby, results.get("z_dir"), results.get("b_x_dir"),
        results.get("b_y_dir"), results.get("transverse_order"))
    if validated[0] != tuple(results.get("b_x_values", ())):
        raise ValueError("2D TMD b_x_values 不一致")
    if validated[1] != tuple(results.get("b_y_values", ())):
        raise ValueError("2D TMD b_y_values 不一致")
    if validated[2] != results.get("z_dir"):
        raise ValueError("2D TMD z_dir 不一致")
    if validated[3] != results.get("b_x_dir"):
        raise ValueError("2D TMD b_x_dir 不一致")
    if validated[4] != results.get("b_y_dir"):
        raise ValueError("2D TMD b_y_dir 不一致")
    if validated[5] != tuple(results.get("transverse_order", ())):
        raise ValueError("2D TMD transverse_order 不一致")
    if results.get("b_unit") != "lattice_spacing_a":
        raise ValueError("2D TMD b_unit 必须为 lattice_spacing_a")
    if results.get("observable_flatten_order") != (
            "z_major_bx_middle_by_minor_c_order"):
        raise ValueError("2D TMD observable flatten order 不一致")

    # 2D 专有恒等式：helicity odd z=0，掩码按 tsep/ins 对齐（broadcast 到 7D）。
    valid = np.asarray(results["valid_insertion_mask"])
    odd = ORIENTATIONS.index("odd_difference")
    odd_z0 = ratio[1, odd, :, :, 0, :, :, :, :, :]
    odd_valid = np.broadcast_to(
        valid[None, None, None, None, :, :, None], odd_z0.shape)
    kw = {"rtol": 5e-12, "atol": 1e-10, "equal_nan": True}
    if not np.allclose(odd_z0[odd_valid], 0.0, **kw):
        raise ValueError("2D TMD helicity odd z=0 恒等式失败")
    return True


def physical_helicity_ratio(
        ratio, *, orientation="odd_difference",
        component="helicity_physical_T_minus_S"):
    """取参考 helicity 的最终 Euclidean 相位投影 ``Re[-i R_H]``。

    对 schema-v2 的 ``combined``，参考 OPE 文件保存的是
    ``Mtiti+Mijij``；理论目标 ``Mtiti-Mijij`` 应在 OPE 层显式选择后
    再进入 ratio。默认直接返回理论目标 ``T_H-S_H``；``component=None``
    才返回指定 orientation 下的全部 component，供显式诊断使用。

    详细说明
    --------
    Args:
        ratio: 至少二维的数组（复数或实数，内部 ``np.asarray(...,
            dtype=np.complex128)``），轴约定
            ``(channel, z_orientation, component, ...)``（来自
            ``calculate_gradient_flow_ratios`` 等 ratio 结果）；只读取
            channel 1（helicity）、指定 orientation 行与（可选）component
            轴（该行的第 0 轴）。允许尾随任意轴（direction,z,tsep,
            insertion,momentum...），返回同尾随形状。
        orientation: ORIENTATIONS 中的名称，默认 ``'odd_difference'``；
            非法名称 ValueError。
        component: 选择规则（关键字）：
            * ``'helicity_physical_T_minus_S'``（默认）：取
              ``selected[1] - selected[2]``，即 ``Mtiti - Mijij``
              （理论目标 OPE ``T_H - S_H``）；要求 component 轴 >=3。
            * ``'helicity_diagnostic_T_plus_S'``：取 ``selected[1] +
              selected[2]``（legacy/诊断 ``T_H + S_H``）；要求 >=3。
            * ``None``：不选分量，返回该 orientation 下全部 component
              （形状保留 component 首维），用于显式诊断。
            * ``COMPONENTS`` 中的其它非 ``'combined'`` 名称（``'Mtiti'``、
              ``'Mijij'``、``'ti'``、``'tj'``、``'ij_single'``）：按索引
              取该 component；要求 selected 的 component 轴长度为 3 或 6
              （即结果保留前三或完整六分量），否则 ValueError。``'combined'``
              被显式拒绝（提示其 legacy 含义并让调用方选物理/诊断名）。
            * 其它字符串/值：ValueError（未知 component）。
    Returns:
        ``np.real(-1j * selected)``（float64 数组或 NumPy 标量）：
        对复数 R，``-i R = Im(R) - i Re(R)``，实部即
        ``Re[-i R] = Im(R)`` 的 Euclidean 相位投影（符号约定由 -1j 给出；
        实部输入输出 0）。shape 为选中后的形状：默认取
        selected[1]-selected[2] 后为 selected 去掉 component 轴的尾随形状；
        component=None 时保留 component 轴；2D ratio 时 selected 为标量，
        默认/非 None 分量因 selected.ndim<1 报错，需至少 3 个 component 轴。
    Raises:
        ValueError: ratio ndim<2；orientation 未知；array.shape[0]<2 或
            shape[1]<=io（缺 helicity/orientation 轴）；需要分量但
            selected.ndim<1 或 selected.shape[0]<3/不在(3,len(COMPONENTS))；
            component=='combined' 或非法 component 名。
    Notes:
        * 只做选取与线性组合/相位投影，不在本函数内修改输入或检查
          finite；NaN 会传播到输出。
        * 统计/ratio 层保持完整复数（不提前取虚部）；只在显示/物理投影
          阶段调用本函数。默认物理结果是最小组合 ``Mtiti-Mijij``；若上游
          OPE 的 ``combined`` 仍存 legacy ``Mtiti+Mijij``，必须通过
          component 显式选择或先在 OPE 层组合，不能把 combined 默当物理。
    """
    array = np.asarray(ratio, dtype=np.complex128)
    if array.ndim < 2:
        raise ValueError("ratio 至少需要 channel/orientation 两个轴")
    try:
        io = ORIENTATIONS.index(orientation)
    except ValueError as exc:
        raise ValueError(f"未知 orientation: {orientation}") from exc
    if array.shape[0] < 2 or array.shape[1] <= io:
        raise ValueError("ratio 缺少 helicity/orientation 轴")
    # channel 1 = helicity；取出该 orientation 的所有 component+尾随轴。
    selected = array[1, io]
    if component == "helicity_physical_T_minus_S":
        if selected.ndim < 1 or selected.shape[0] < 3:
            raise ValueError("ratio 未保存 Mtiti/Mijij component")
        selected = selected[1] - selected[2]
    elif component == "helicity_diagnostic_T_plus_S":
        if selected.ndim < 1 or selected.shape[0] < 3:
            raise ValueError("ratio 未保存 Mtiti/Mijij component")
        selected = selected[1] + selected[2]
    elif component is not None:
        if component not in COMPONENTS:
            raise ValueError(f"未知 component: {component}")
        # combined 在 helicity 是 legacy T_H+S_H，不能默默当物理目标。
        if component == "combined":
            raise ValueError(
                "helicity combined 是 legacy T_H+S_H；请显式选择 "
                "helicity_physical_T_minus_S 或 "
                "helicity_diagnostic_T_plus_S")
        # 仅允许保留前三组件或完整六组件的 ratio（便于按 index 安全取）。
        if selected.ndim < 1 or selected.shape[0] not in (3, len(COMPONENTS)):
            raise ValueError(
                "按 component 选择时，ratio 必须保留前三组件或完整六组件轴")
        component_index = COMPONENTS.index(component)
        if component_index >= selected.shape[0]:
            raise ValueError(f"ratio 未保存 component: {component}")
        selected = selected[component_index]
    # Euclidean 相位投影：Re[-i R_H] = Im(R_H)（-i*(a+ib)=b-ia）。
    return np.real(-1j * selected)


def validate_gradient_flow_ratio_results(results, *, nconf=None):
    """验证 ratio-v2 结果的轴、复数 dtype、orientation 与 component 恒等式。

    详细校验步骤（通过返回 True，否则 ValueError）
    ----------------------------------------------
    * **数组/形状/dtype**：
      1. ``ratio`` 必须 ndim==8 且前两轴 ``(2,4)``；``c3_mean``、
         ``ratio_jackknife_mean``、``ratio_jackknife_bias_corrected`` 必须
         shape 与 ``ratio`` 完全一致；这四个数组的 ``dtype.kind`` 必须为
         ``'c'``（复数，不自动转换）。
      2. ``ratio_jackknife_error_real``/``_imag`` shape 与 ratio 一致且
         ``dtype.kind`` 必须为 ``'f'``（实浮点）。
      3. ``c2_mean`` 必须 shape ``(2, ndir, ndt, nmom)``（ndir=shape3,
         ndt=shape5, nmom=shape7），dtype kind=='c'、全部 finite、无任何
         元素 ==0（"c2_mean 不能含零分母"），且 ``np.array_equal(c2[0],
         c2[1])``（两个 channel 共享 nopol c2_mean）。
    * **valid mask**：``valid_insertion_mask`` shape 必须
      ``(ndt,nins)``（ndt=shape5、nins=shape6），**dtype 必须为
      np.dtype(bool)**（exact）。
    * **schema/metadata**：
      ``nconf is not None`` 时必须 int>=2；``results.get("schema")==
      RATIO_SCHEMA``；``denominator_polarization=='nopol'``；
      ``polarization_for_channel == POLARIZATION_FOR_CHANNEL``（dict 相等）；
      ``do_jackknife`` 必须是 bool/np.bool_；``channel_labels` 转 tuple
      等于 ``CHANNELS``；``z_orientation_labels`` 转 tuple 等于
      ``ORIENTATIONS``；``component_labels`` 转 tuple 长度等于
      ``ratio.shape[2]`` 且无重复；``axes`` 转 tuple 等于 8 元组基础轴名。
    * **valid/invalid 填充**：
      ``expanded_valid=np.broadcast_to(valid[None,None,None,None,None,:,:,
      None], ratio.shape)``（valid 的 (tsep,ins) 对齐 ratio 轴 6,7）。
      对 ``c3_mean``、``ratio``：有效位置必须全 finite（"有效插入含非
      有限值"），无效位置必须全 **NaN**（``np.isnan(...).all()``；复数
      构造为 nan+1j*nan 也满足 isnan 全真）。对 jackknife 四数组：
      - ``do_jackknife=True``：有效位置全 finite、无效位置全 NaN；且
        ``error_real/error_imag`` 在有效位置必须 >=0，否则"jackknife
        误差不能为负"。
      - ``do_jackknife=False``：四个 jackknife 数组必须**全部**为 NaN
        （"do_jackknife=False 时 {name} 必须全部为 NaN"），否则 ValueError。
    * **samples**：若存在 ``ratio_jackknife_samples``：
      必须 ndim==ratio.ndim+1，shape 必须为 ``ratio.shape+(nconf_sample,)``
      且 nconf_sample==samples.shape[-1]；若传了 ``nconf`` 则
      nconf_sample==int(nconf)；``do_jackknife=False`` 时禁止存在（"不得
      保存 jackknife samples"）；扩展掩码为
      ``valid[None,None,None,None,None,:,:,None,None]`` 后要求有效位置全
      finite、无效位置全 NaN（"有效位置含非有限值"/"无效位置必须为
      NaN"）。
    * **中心关系**：``denominator = c2[0][None,None,None,:,None,:,None,:]``
      （形状对齐 ratio 的 dir/tsep/momentum 轴，广播到 channel/
      orientation/component/z/insertion）；算
      ``expected_ratio=c3/denominator``；要求
      ``np.allclose(ratio[expanded_valid], expected_ratio[expanded_valid],
      rtol=5e-12, atol=1e-10)`` 否则"central ratio 与 c3_mean/c2_mean
      不一致"。
    * **orientation/odd z=0 恒等式**（仅当 ``ratio.shape[2]==len(
      COMPONENTS)==6`` 且 ``labels==COMPONENTS``）：
      取 ``input_precision=results.get("input_precision","complex128")``；
      complex64 时 ``rtol=3e-5,atol=2e-6``，否则 ``rtol=5e-12,
      atol=1e-10``（equal_nan=True）；用
      ``_orientation_identity_matches`` 检查
      ``ratio[:,even_sum] vs plus_z_raw+minus_z_raw``（sign=+1）与
      ``ratio[:,odd_difference] vs plus_z_raw-minus_z_raw``（sign=-1）全
       True，否则"ratio orientation linear identities failed"。
      再对 ``c3_mean`` 与 ``ratio`` 各自取
      ``odd_z0=array[1,odd_difference,:,:,0,:,:,:]``（helicity/odd/全部
      comp,dir、z=0、全部 tsep/ins/mom），``odd_valid=broadcast_to(
      valid[None,None,:,:,None], odd_z0.shape)``（对齐 tsep/ins），要求
      ``np.allclose(odd_z0[odd_valid],0.0, **kw)``，否则
      "{name} helicity odd z=0 恒等式失败"。若 component 形状/标签非
      标准 6 分量则跳过这两类恒等式检查。
    Args/Returns/Raises:
        ``results`` 为基础 ``calculate_gradient_flow_ratios``（或 flatten
        后的 TMD 校验中间视图）结果字典；``nconf`` 可选组态数。成功返回
        ``True``；任一字段缺失/形状/dtype/schema/恒等式失败抛
        ``ValueError``（或缺失键 KeyError，如必要字段不存在）。
    Notes:
        这是 schema-v2 的最终“数据-元数据一致性”门：不修复、不截断、
        不把 NaN 当通过；所有容差固定（input_precision 仅影响恒等式
        部分）。它不检查物理有效性/误差量级/平台状态，那些属于上层
        工作流门。
    """
    ratio = np.asarray(results["ratio"])
    c3 = np.asarray(results["c3_mean"])
    c2 = np.asarray(results["c2_mean"])
    jk_mean = np.asarray(results["ratio_jackknife_mean"])
    jk_bias = np.asarray(results["ratio_jackknife_bias_corrected"])
    errors = (
        np.asarray(results["ratio_jackknife_error_real"]),
        np.asarray(results["ratio_jackknife_error_imag"]),
    )
    if ratio.ndim != 8 or ratio.shape[0:2] != (2, 4):
        raise ValueError(
            "ratio 必须为 (channel=2,orientation=4,...) 八轴数组，"
            f"收到 {ratio.shape}"
        )
    # 统计层必须保留复数 dtype（不自动 real/imag 拆分）；误差字段必须实浮点。
    complex_arrays = (ratio, c3, jk_mean, jk_bias)
    if any(array.dtype.kind != "c" for array in complex_arrays):
        raise ValueError("ratio/c3/jackknife 结果必须保持复数 dtype")
    if any(array.shape != ratio.shape for array in (c3, jk_mean, jk_bias)):
        raise ValueError("ratio/c3/jackknife 形状不一致")
    for error in errors:
        if error.shape != ratio.shape or error.dtype.kind != "f":
            raise ValueError("ratio jackknife 误差形状/dtype 错误")
    ndir, nz, ndt, nins, nmom = (
        ratio.shape[3], ratio.shape[4], ratio.shape[5],
        ratio.shape[6], ratio.shape[7],
    )
    if c2.shape != (2, ndir, ndt, nmom):
        raise ValueError(
            "c2_mean 必须为 (channel=2,direction,tsep,momentum)，"
            f"收到 {c2.shape}"
        )
    # 分母必须有限复数、无零、两 channel 完全共享同一 nopol 分母。
    if c2.dtype.kind != "c" or not np.isfinite(c2).all():
        raise ValueError("c2_mean 必须是有限复数")
    if np.any(c2 == 0.0):
        raise ValueError("c2_mean 不能含零分母")
    if not np.array_equal(c2[0], c2[1]):
        raise ValueError("两个 channel 必须共享 nopol c2_mean 分母")
    valid = np.asarray(results["valid_insertion_mask"])
    if valid.shape != (ndt, nins) or valid.dtype != np.dtype(bool):
        raise ValueError(
            "valid_insertion_mask 形状/dtype 错误: "
            f"{valid.shape}, {valid.dtype}"
        )
    if nconf is not None and int(nconf) < 2:
        raise ValueError("ratio-v2 需要至少两个组态")
    if results.get("schema") != RATIO_SCHEMA:
        raise ValueError("ratio schema 不一致")
    if results.get("denominator_polarization") != "nopol":
        raise ValueError("ratio-v2 denominator 必须是 nopol")
    if results.get("polarization_for_channel") != POLARIZATION_FOR_CHANNEL:
        raise ValueError("channel polarization metadata 不一致")
    do_jackknife = results.get("do_jackknife")
    if not isinstance(do_jackknife, (bool, np.bool_)):
        raise ValueError("do_jackknife 必须是显式布尔元数据")
    do_jackknife = bool(do_jackknife)
    if tuple(results.get("channel_labels", ())) != tuple(CHANNELS):
        raise ValueError("channel_labels 不一致")
    if tuple(results.get("z_orientation_labels", ())) != tuple(ORIENTATIONS):
        raise ValueError("z_orientation_labels 不一致")
    labels = tuple(results.get("component_labels", ()))
    if len(labels) != ratio.shape[2] or len(set(labels)) != len(labels):
        raise ValueError("component_labels 与 ratio component 轴不一致")
    expected_axes = (
        "channel", "z_orientation", "component", "direction",
        "z", "tsep", "insertion", "momentum_abs",
    )
    if tuple(results.get("axes", ())) != expected_axes:
        raise ValueError("ratio axes 不一致")

    # 把 valid(tsep,ins) 广播到 8D ratio；有效位置必须 finite，无效位置必须 NaN。
    expanded_valid = np.broadcast_to(
        valid[None, None, None, None, None, :, :, None],
        ratio.shape,
    )
    for name, array in (("c3_mean", c3), ("ratio", ratio)):
        if not np.isfinite(array[expanded_valid]).all():
            raise ValueError(f"{name} 的有效插入含非有限值")
        if not np.isnan(array[~expanded_valid]).all():
            raise ValueError(f"{name} 的无效插入必须全部为 NaN")
    jackknife_arrays = (
        ("ratio_jackknife_mean", jk_mean),
        ("ratio_jackknife_bias_corrected", jk_bias),
        ("ratio_jackknife_error_real", errors[0]),
        ("ratio_jackknife_error_imag", errors[1]),
    )
    if do_jackknife:
        # jackknife 开启：有效位置 finite/无效 NaN，且实虚误差非负。
        for name, array in jackknife_arrays:
            if not np.isfinite(array[expanded_valid]).all():
                raise ValueError(f"{name} 的有效插入含非有限值")
            if not np.isnan(array[~expanded_valid]).all():
                raise ValueError(f"{name} 的无效插入必须全部为 NaN")
        if np.any(errors[0][expanded_valid] < 0.0) or np.any(
                errors[1][expanded_valid] < 0.0):
            raise ValueError("jackknife 误差不能为负")
    else:
        # 关闭时必须全 NaN（不能残留旧值或把中心值塞进 jackknife 字段）。
        for name, array in jackknife_arrays:
            if not np.isnan(array).all():
                raise ValueError(
                    f"do_jackknife=False 时 {name} 必须全部为 NaN")

    if "ratio_jackknife_samples" in results:
        samples = np.asarray(results["ratio_jackknife_samples"])
        if samples.ndim != ratio.ndim + 1:
            raise ValueError("ratio_jackknife_samples 必须多一个 conf 轴")
        sample_nconf = int(samples.shape[-1])
        if samples.shape != ratio.shape + (sample_nconf,):
            raise ValueError("ratio_jackknife_samples shape 错误")
        if nconf is not None and sample_nconf != int(nconf):
            raise ValueError("ratio_jackknife_samples 的 conf 轴不一致")
        if not do_jackknife:
            raise ValueError(
                "do_jackknife=False 时不得保存 jackknife samples")
        samples_valid = np.broadcast_to(
            valid[None, None, None, None, None, :, :, None, None],
            samples.shape,
        )
        if not np.isfinite(samples[samples_valid]).all():
            raise ValueError("ratio_jackknife_samples 有效位置含非有限值")
        if not np.isnan(samples[~samples_valid]).all():
            raise ValueError("ratio_jackknife_samples 无效位置必须为 NaN")

    # 中心恒等式：ratio == c3_mean / c2_mean[0]（分母按 dir/tsep/mom 广播）。
    denominator = c2[0][None, None, None, :, None, :, None, :]
    expected_ratio = c3 / denominator
    if not np.allclose(
            ratio[expanded_valid], expected_ratio[expanded_valid],
            rtol=5e-12, atol=1e-10):
        raise ValueError("central ratio 与 c3_mean/c2_mean 不一致")

    # 仅标准 6 分量且 labels 精确等于 COMPONENTS 时校验 orientation/odd z=0 恒等式。
    if ratio.shape[2] == len(COMPONENTS) and labels == COMPONENTS:
        input_precision = results.get("input_precision", "complex128")
        kw = (
            {"rtol": 3e-5, "atol": 2e-6, "equal_nan": True}
            if input_precision == "complex64"
            else {"rtol": 5e-12, "atol": 1e-10, "equal_nan": True}
        )
        oi = {name: ORIENTATIONS.index(name) for name in ORIENTATIONS}
        # 线性组合恒等式：even_sum = plus + minus；odd_difference = plus - minus。
        checks = (
            _orientation_identity_matches(
                ratio[:, oi["even_sum"]],
                ratio[:, oi["plus_z_raw"]],
                ratio[:, oi["minus_z_raw"]], +1.0, input_precision),
            _orientation_identity_matches(
                ratio[:, oi["odd_difference"]],
                ratio[:, oi["plus_z_raw"]],
                ratio[:, oi["minus_z_raw"]], -1.0, input_precision),
        )
        if not all(bool(np.asarray(check).all()) for check in checks):
            raise ValueError("ratio orientation linear identities failed")
        # helicity（channel 1）+ odd_difference 在 z=0 的有效插入必须为 0。
        for name, array in (("c3_mean", c3), ("ratio", ratio)):
            odd_z0 = array[1, oi["odd_difference"], :, :, 0, :, :, :]
            odd_valid = np.broadcast_to(
                valid[None, None, :, :, None], odd_z0.shape
            )
            if not np.allclose(odd_z0[odd_valid], 0.0, **kw):
                raise ValueError(f"{name} helicity odd z=0 恒等式失败")
    return True


__all__ = [
    "RATIO_SCHEMA", "TMD_RATIO_SCHEMA", "TMD_RATIO_2D_SCHEMA",
    "POLARIZATION_FOR_CHANNEL",
    "covariance_ratio_estimator", "calculate_gradient_flow_ratios",
    "calculate_gradient_flow_tmd_ratios",
    "calculate_gradient_flow_tmd_ratios_2d",
    "calculate_gradient_flow_tmd_ratios_from_configurations",
    "calculate_gradient_flow_tmd_ratios_2d_from_configurations",
    "calculate_ratios",
    "physical_helicity_ratio", "validate_gradient_flow_ratio_results",
    "validate_gradient_flow_tmd_ratio_results",
    "validate_gradient_flow_tmd_ratio_2d_results",
]
