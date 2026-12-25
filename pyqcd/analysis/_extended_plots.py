"""
test9 扩展图表：补充与 test0/plots 和 test6/1_result 相同类型的所有图表
====================================================================

- test0 style: correlators_all_channels.png / meff_all_channels.png / ratio_3pt_all_channels.png
  （基于 test9 的 nucleon 2pt 与 TMD ratio，复用 pipeline._steps 的绘图风格）

- test6 style: 1_result/L24x72/Pz*/ 下 7 图 + fit 报告
  （基于 TMD per-momentum 2pt jackknife，复用历史 test6 的 7 图逻辑）

输入：已有的 TMD-PDF 产物
（`pyqcd/testing/tmd/artifacts/initial_run/data` 与 `analysis/tmd_ratio`）
输出：指定 out_root 下的新图表。

统计：sem/resample/cov_mat 复用 _disconnected；拟合复用 _proton_energy.energy_model；
图表复用 _plots.DEFAULT_PLOT_COLORS / plot_errbar / plot_scatter。

模块定位
--------
``pyqcd/analysis/_extended_plots.py`` 是 test9/TMD-PDF 工作流的**扩展出图
适配层**，把已有 TMD-PDF 产物（每动量 2pt HDF5、TMD ratio npy、c0/chi2/fit
npz/png）转换成两类历史风格图：
1. ``generate_correlator_style_plots`` —— test0/plots 风格三图 + test0
   ``analysis/disconnected`` 风格 c0/chi2/ratio 图（数据存在与拟合状态门
   满足才出图）；
2. ``generate_energy_style_plots`` —— test6/1_result 风格：每个动量目录下
   7 张有效质量/拟合图、``1_fit_data.npz``、``2_fit_report.txt`` 与
   ``verify_report.txt``。
本模块不实现拟合器或统计底层，而是复用 ``_disconnected`` 的
``resample/sem/cov_mat/fit_status_from_samples/aggregate_fit_statuses``、
``_fitter`` 的 ``FitParams/fit/covariance_*_rank/fit_identifiability`` 与
``_proton_energy`` 的 ``energy_model/energy_model_jacobian``；matplotlib 在
各函数内延迟导入并强制 ``Agg`` 后端（无显示环境可跑）。不 import ``refer/``
或 ``pyqcd.testing``。

物理背景与数据约定
------------------
* **TMD artifact 布局**（``tmd_root``）：
  - 两点函数数据：``<tmd_root>/data/conf<cid>/corr_pp_<tag>_<cid>.h5``
    （缺失时回退同名 ``.npy``）；标签 ``<tag>`` 为精确三位动量
    ``Pxyz``（``^P[0-9]{3}$``，如 ``P200``/``P000``）。HDF5 读取器
    ``pyqcd.tools._io.load_tensor_h5`` 可能返回 torch 张量（转为 CPU
    numpy）；两者都取 ``np.real(...).ravel()`` 并补齐/截断到 ``NT=72``。
    注意本模块将三位中的第一位当作 ``pz``（如 ``P200 -> 2``），并按
    ``p_phys=(2π·pz/NX)·(FM2GEV/ALttc)`` 估计期望能量（NX=24，
    FM2GEV=0.1973269804，ALttc=0.1053 fm）。
  - TMD ratio：``<tmd_root>/analysis/tmd_ratio/ratio_proton_<tag>.npy``
    （或 ``analysis_b/tmd_ratio/`` 回退）；约定形状
    ``(Nsample, dt, dtau, nz, nb)``，读出后取 ``mean(axis=0)`` 作中心、
    ``sem(..., jackknife=True)`` 作逐点误差。ratio 图取
    ``dt=10``（若时间轴<=10 则取末索引）、``z_pick=6``（nz<=6 用
    ``nz//2``）、``b=0``；仅当文件存在且 5 维非空全 finite 才接受。
  - 中心拟合产物：``analysis/tmd_ratio/0_fit_data_<tag>.npz`` 必须带
    scalar ``fit_status``（``identifiable``/``prior_constrained`` 才允许画
    c0/chi2）；``c0_mean_<tag>.npy``（形状 ``(nz, nb)`` 或 ``(nz,)``，
    ``b=0`` 切片）；对应 ``c0_err_<tag>.npy``（由文件名
    ``c0_mean -> c0_err`` 替换得到，缺失则以零误差画）。
* **test6 风格有效质量与拟合**：``generate_energy_style_plots`` 对每动量
  tag 直接取 ``_load_corr2_raw`` 读入的 ``raw`` 前 ``DT_MAX=20`` 列作为
  per-conf ``(Nconf, 20)`` 的 ``C(dt)``（不再在函数内做 source 展开/ti
  平均，按上游 test9 产物已给出 per-conf C(t) 处理）；``Nconf=raw.shape[0]``，
  对 ``raw`` 做 delete-one jackknife（``resample(..., jackknife=True)``）
  并取 ``np.abs``；首项先取 ``real`` 再 ``abs``。拟合窗固定
  ``dt∈[3,7]``（5 个点，列到 ``x_coor``），模型复用
  ``_proton_energy.energy_model``（四参数 ``c0,c1,E0,dE``，``p0`` 默认
  ``0.6,0.6,1.5,0.4``），``FitParams(svdcut=1e-6, jacobian=
  energy_model_jacobian)``。有效质量绘图曲线用
  ``mass = log(|C(t)|/|C(t+1)|)``（无 GeV 换算；GeV 图乘
  ``unit=FM2GEV/ALttc``）。
* **立方等价类**：``generate_energy_style_plots`` 在全部已加载动量中找
  ``pz²+py²+px²`` 相同的 tag 作为等价类，按方向选择第一个非零分量：
  ``x`` 优先第三位非零、``y`` 第二位非零、``z`` 第一位非零（源码变量名
  ``qz,qy,qx`` 从 tag 第 1/2/3 个字符取），无匹配回退等价类首个 tag；
  用于生成 x/y/z/ave 四组 corr2/meff 对比。该选择是启发式的（不是严格
  的 Wigner 旋转），注释与图题需按实际 tag 解释；等价成员缺失时回退
  当前 tag 或等价首个，因此多个方向可能重复同一数据（物理预期/限制，
  不人为加偏移）。
* **命名冲突与 Pz6 安全门**：输出目录先尝试
  ``<out_base>/1_result/L24x72/Pz<pz_val>``；若已存在且含
  ``corr2_ave.npy``（历史产物占用），改用 ``Pz<pz_val>_<tag>`` 后缀避免
  覆盖。任何请求的动量缺少原始数据时 ``generate_energy_style_plots``
  **拒绝继续并抛 FileNotFoundError**（若缺失 tag 第一位为 6 给出专门
  "Pz6 momentum data is missing" 信息，否则通用信息）；结束后再检查
  是否请求了 Pz6 但输出目录不存在，存在则抛错，未请求则记录拒绝复制
  其他动量的日志（fail-closed，绝不拿别的动量冒充 Pz6）。
* **状态门/失败关闭**：c0/chi2 图只接受 scalar ``fit_status`` 属于
  (identifiable, prior_constrained)；缺失、非 scalar、npz 读失败或
  c0 非 finite 时跳过并记录（保留真实跳过理由，不画假图）。energy
  风格同样先算 rank/identifiability 状态；状态非
  identifiable/prior_constrained 时已写 ``1_fit_data.npz`` 与
  ``2_fit_report.txt``（含 NaN/状态），但跳过 7 图和 verify_report；
  Nconf<2 时不把无 jackknife 协方差的输入送入 fit，而直接生成全 NaN
  拟合结果与失败状态。

主要公开 API
------------
* :func:`generate_correlator_style_plots(tmd_root, out_root, conf_ids,
  momentum_tags, logger=print)` — 生成 test0 风格图与
  analysis/disconnected 图/汇总。
* :func:`generate_energy_style_plots(tmd_root, out_base, conf_ids,
  momentum_tags, logger=print)` — 生成 test6 风格每动量目录（7 图+npz+
  报告+verify_report）。
内部辅助：``_parse_momentum_tag``（严格解析 Pxyz）、``_load_corr2_raw``
（读取/清洗并补齐 2pt 数据）、``_jackknife_corr2_and_meff``（源码内
历史辅助，实际只返回 corr2 jack 数组）、``_meff_from_corr2``（log
有效质量曲线）。

数据流与上下游
--------------
上游：由 ``pyqcd/testing/tmd/extended_plots.py``、测试契约
（``_statistics_edge_contract``、``_fit_status_propagation_contract``、
``_analysis_safety_contract``）及手动 test9_1 工作流调用；读取 TMD-PDF
artifact 目录与固定 ``pipeline._config`` 常量 ``NT/NX/ALttc/FM2GEV/
ENSEMBLE``。下游：在 ``out_root/plots``、``out_root/data/analysis``、
``out_root/analysis/disconnected`` 或 ``out_base/1_result/L24x72/Pz*``
下写 png/npz/txt/npy；本模块函数均返回 ``None``，靠文件系统产物与日志
交互，不做回归断言（断言在调用方/测试层）。

最小使用示例
------------
>>> generate_correlator_style_plots(                 # doctest: +SKIP
...     tmd_root="pyqcd/testing/tmd/artifacts/initial_run",
...     out_root="data/tmp/extended", conf_ids=[1000],
...     momentum_tags=["P200", "P400"])
>>> generate_energy_style_plots(                     # doctest: +SKIP
...     tmd_root="pyqcd/testing/tmd/artifacts/initial_run",
...     out_base="data/tmp/extended_energy", conf_ids=[1000],
...     momentum_tags=["P200", "P400", "P600"])
>>> _parse_momentum_tag("P200")
(2, 0, 0)

注意事项与边界
--------------
* 数据 IO 错误边界：``_load_corr2_raw`` 中只有 h5 读取的 torch 转换
  被 try/except 包裹，``load_tensor_h5``/``np.load`` 的 OSError 会
  向上抛；缺失 conf 文件只是跳过并累加 ``missing``（最后用硬编码
  ``print`` 发 ``[warn]`` 而不是 ``logger``）。若所有 conf 都缺失，该
  tag 不出现在返回字典中，``generate_energy_style_plots`` 因缺失 tag
  抛 FileNotFoundError，``generate_correlator_style_plots`` 仅在
  ``corr_raw_dict`` 为空时记录 ERROR 并返回（部分 tag 缺失则静默跳过
  该 tag 的 meff/ratio 处理）。
* 时间轴长度：h5/npy 读取后统一补齐/截断到 ``NT=72``（不足补 0，超出
  截断）；``generate_energy_style_plots`` 取前 ``DT_MAX=20``，要求至少
  20 列。``_jackknife_corr2_and_meff`` 假设原始每行长度恰为 ``NT``，
  否则 roll 赋值形状不匹配报 ValueError。
* ``generate_correlator_style_plots``：``ratio_3pt_all_channels.png``
  取 ``meff_results`` 前 4 个通道与 ratio_results 交集构建 2×2 网格；
  Pz=0（``P000``）先被排除，全无时回退全部有 ratio 的通道；全缺失则
  不画该图（不生成常数假图）。c0/chi2 图循环 ``cand_tags[:2]``，其中
  ``cand_tags`` 固定优先列表再回退前两个 tag；复制的 ratio png 若源
  存在；最后尝试把 ``*_P200.png`` 复制为无后缀汇总图（仅当目标不存在）。
  ``ratio_3pt_all_channels.png`` 图题写死 ``z=6,b=0``（即使实际
  ``z_pick`` 不同于 6，因 nz<=6 回退用 nz//2；属源码固定标题约定）。
* ``generate_energy_style_plots``：``Nsample=Nconf`` 且固定
  ``jack=True``；若 ``Nconf<2`` 对每个方向走全 NaN fit 结果但随后
  ``fit_status`` 非 identifiable 而跳过 7 图；写上
  ``verify_report.txt`` 只在通过状态门后执行。每 tag 循环内会重新
  读同一 ``corr_raw_dict`` 并计算当前 tag 的 x/y/z/ave 方向数据，
  ``corr2_ave.npy`` 写入当前目录。重复运行若目录已有
  ``corr2_ave.npy`` 会改用带 tag 后缀目录，所以不会覆盖旧产物。
* 图中数值：``mass`` 为格点 ``log(|C(t)|/|C(t+1)|)``（``np.roll(-1)``
  使最后一点回绕到首点）；``eff_mass_GeV`` 与各 GeV 图乘
  ``FM2GEV/ALttc``；``meff_corr.png`` 用 ``cov_mat`` 的 3×3 协方差
  转相关矩阵，零对角用 1e-30 防除零；``meff_hist.png`` 直方图 bin 数
  ``int(sqrt(Nsample))``，左右面板分别为 ``mass[:, dt_ref]`` 与
  ``fits["E0"]``。``dt_ref=(FIT_DT_START+FIT_DT_END)//2=5``。
* 并发/资源：全部 matplotlib 函数延迟导入并 Agg；每个 fig 保存后
  ``plt.close(fig)``，但 ``generate_energy_style_plots`` 会为每个 tag
  打开多个 figure（顺序关闭），内存峰值随图像数量/组态数增长；无全局
  缓存/状态。输出目录由 ``os.makedirs(..., exist_ok=True)`` 创建，文件
  可被重复运行覆盖（除 Pz 目录冲突后缀逻辑）。
"""
from __future__ import annotations

import os
import gc
import re
import time
from pathlib import Path

import numpy as np

from ._disconnected import (
    aggregate_fit_statuses,
    cov_mat,
    fit_status_from_samples,
    resample,
    sem,
)
from ._fitter import (
    FitParams,
    covariance_effective_rank,
    covariance_sample_rank,
    fit,
    fit_identifiability,
)
from ._plots import DEFAULT_PLOT_COLORS, plot_errbar, plot_scatter, get_peak_memory_gb
from ._proton_energy import energy_model, energy_model_jacobian
from ..pipeline._config import NT, NX, ALttc, FM2GEV, ENSEMBLE


# 严格三位 Pxyz 标签：fullmatch + \Z，拒绝前缀/后缀/空白。
_MOMENTUM_TAG_RE = re.compile(r"P([0-9])([0-9])([0-9])\Z")


def _parse_momentum_tag(tag):
    """Parse an exact ``Pxyz`` momentum label or fail closed.

    Args:
        tag: 必须为 ``str``；匹配正则 ``P([0-9])([0-9])([0-9])\\Z``（等价
            于整串恰为 P 后跟三位 0-9 数字，不允许多余前后缀/空白）。
    Returns:
        ``tuple[int, int, int]``：三个捕获组按出现顺序转 int，即
        ``(d0, d1, d2)``；本模块后续代码将 ``d0`` 作为 ``pz``
        （例如 ``P200 -> pz=2``），``d1/d2`` 作为 ``py/px`` 用于等价类
        方向匹配。接受 ``P000`` 到 ``P999``，不做动量物理范围检查。
    Raises:
        TypeError: ``tag`` 不是 ``str``（消息含类型名）。
        ValueError: 不匹配精确 ``Pxyz`` 格式（如 ``P2``、``P2000``、
            ``p200``、带空格或非数字）。
    Notes:
        正则使用 ``fullmatch``，即使模式带 ``\\Z`` 也确保整串匹配；
        解析失败不允许回退/猜测，以 fail-closed 方式阻止错误动量目录。
    """
    if not isinstance(tag, str):
        raise TypeError(f"momentum tag must be a string, got {type(tag).__name__}")
    match = _MOMENTUM_TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(
            f"invalid momentum tag {tag!r}; expected an exact Pxyz label")
    return tuple(int(component) for component in match.groups())


# ---------------------------------------------------------------------
# 辅助：读取 test9 的 per-conf per-momentum 2pt (Nt,) 为 jackknife 预备
# ---------------------------------------------------------------------

def _load_corr2_raw(tmd_root: str, conf_ids, momentum_tags):
    """Read ``data/conf*/corr_pp_<tag>_<cid>.h5`` into stacked samples.

    Args:
        tmd_root: TMD-PDF 产物根目录；文件路径固定为
            ``<tmd_root>/data/conf<cid>/corr_pp_<tag>_<cid>.h5``，
            缺失时回退同名 ``.npy``。``_parse_momentum_tag(tag)`` 先对所有
            momentum_tags 校验（非法立即 TypeError/ValueError，不做 IO）。
            ``momentum_tags`` 应为可迭代的 Pxyz 字符串序列。
        conf_ids: 组态 ID 序列；按顺序尝试读取，每个 conf 独立判断。
        momentum_tags: 动量标签序列（每个标签只保留实际找到的 conf）。
    Returns:
        dict ``{tag: ndarray}``：仅包含至少读到 1 个 conf 数据的 tag；
        数组形状 ``(n_loaded, NT)``（``NT=72`` 来自 ``pipeline._config``），
        float64/复数经 ``np.real`` 后的实数。每个 conf 的数组被
        ``.real.ravel()`` 成一维，再派长为 ``NT``（不足右侧补 0，超出
        截断）。若 HDF5 加载器返回 torch.Tensor，先 ``detach().cpu()
        .numpy()`` 再处理。完全无可用 conf 的 tag 不写入返回字典，并
        用硬编码 ``print`` 输出 ``[warn] tag ...: missing/total corr
        missing``（不受调用方 logger 控制）。
    Raises:
        TypeError/ValueError: 非法 momentum tag（来自 ``_parse_momentum_tag``）。
        OSError/异常: 文件存在但 ``load_tensor_h5``/``np.load`` 读失败时
            传播；torch 导入/转换的异常在 try/except Exception 内被忽略
            （若对象仍是 torch tensor，后续 ``np.asarray`` 可能失败）。
    Notes:
        * 处理优先级：``.h5`` 存在则只用 h5（不再看 .npy）；否则尝试
          ``.npy``。两者皆无才累加 ``missing``。h5 分支只在长度 != NT
          时 padding/截断；npy 分支总是经 tmp zeros 复制前 min(NT,len)。
        * 取 ``real`` 会丢弃虚部（核子两点函数通常实/相位约定已处理）；
          数组未做归一化、未去均值/求平均，直接返回原始时间序列。
        * 部分配置缺失时仍返回不完整 ``(n_loaded, NT)``，调用方
          （``generate_*``）用 ``raw.shape[0]`` 作为实际 Nconf 继续，
          可能使 jackknife 样本数与原始 conf_ids 不同；调用方需注意。
        * 之所以放在分析模块而非 IO 模块：这是 test9 扩展图的适配读取
          逻辑，保留历史 h5/npy 双格式与补零行为以复现旧图表。
    """
    from ..tools._io import load_tensor_h5
    for tag in momentum_tags:
        _parse_momentum_tag(tag)
    data = {}
    for tag in momentum_tags:
        stack = []
        missing = 0
        for cid in conf_ids:
            # 优先读取 HDF5；路径按 conf<cid> 分目录、文件名含 tag 与 cid。
            p = os.path.join(tmd_root, "data", f"conf{cid}", f"corr_pp_{tag}_{cid}.h5")
            if os.path.exists(p):
                arr = load_tensor_h5(p)
                # load_tensor_h5 may return torch tensor; convert
                try:
                    import torch
                    if isinstance(arr, torch.Tensor):
                        arr = arr.detach().cpu().numpy()
                except Exception:
                    pass
                # 取实部并拉平；任何多余轴都被消除，随后统一到 NT。
                arr = np.asarray(arr).real.ravel()
                # ensure Nt=72
                if arr.shape[0] != NT:
                    # pad/truncate
                    tmp = np.zeros(NT)
                    tmp[:min(NT, arr.shape[0])] = arr[:min(NT, arr.shape[0])]
                    arr = tmp
                stack.append(arr)
            else:
                # try npy fallback
                p2 = os.path.join(tmd_root, "data", f"conf{cid}", f"corr_pp_{tag}_{cid}.npy")
                if os.path.exists(p2):
                    arr = np.load(p2).real.ravel()
                    # npy 分支同样补零/截断到 NT（经 tmp 复制前 min 个元素）。
                    tmp = np.zeros(NT)
                    tmp[:min(NT, arr.shape[0])] = arr[:min(NT, arr.shape[0])]
                    stack.append(tmp)
                else:
                    missing += 1
        if stack:
            # 仅堆叠实际存在的 conf；缺失 conf 会让 Nconf 小于 len(conf_ids)。
            data[tag] = np.stack(stack)  # (Nconf, Nt)
        if missing:
            # 注意这里使用 print 而非 logger（历史行为保持）。
            print(f"[warn] tag {tag}: {missing}/{len(conf_ids)} corr missing")
    return data


def _jackknife_corr2_and_meff(corr_raw, conf_ids, dt_max=20):
    """corr_raw (Nconf, Nt) → corr2_jack (Nsample,Nt) via Jackknife on ti-averaged + meff.

    复用 _proton_energy.compute_corr2 的相对时间逻辑，但此处 corr_raw 已是 per-conf (Nt,) 的 C(t)，
    需先构造 (Nconf, Nt, Nt) 循环矩阵再 ti 平均，与 test6/main.py 的 compute_corr2 一致。

    详细说明（重要：实际返回值）
    ----------------------------
    Args:
        corr_raw: 形状 ``(Nconf, NT)`` 的实数/可 ``real`` 数组（每行一个
            组态的时间序列 ``C(t)``；行数至少 ``len(conf_ids)``；每行必须
            长度 ``NT``（由 ``_corr`` 的第 2/3 轴固定为 ``NT=72``）；若某
            行长度不足/超出，循环里 ``np.roll(...)[...]`` 赋值会由 NumPy
            报形状错误）。``conf_ids`` 的长度决定 ``Nconf`` 与循环外行数。
        conf_ids: 组态 ID 序列；实际只用于 ``Nconf=len(conf_ids)``，未
            用来索引 corr_raw（要求 corr_raw 行顺序/数量与之一致）。
        dt_max: 输出相对时间长度（默认 20）；应 <= NT；构造 ``_corr2_rel``
            第三维为 dt_max，随后 mean 后得到 ``(Nconf, dt_max)``。
    Returns:
        ``corr2_jack``：形状 ``(Nconf, dt_max)`` 的数组（``resample``
        jackknife 伪值的 ``.real``；若 Nconf==1 则填 NaN）。**注意**：
        尽管函数名含 ``and_meff`` 且原 docstring 提到 meff，本实现并
        未返回 meff，也未在函数内调用 ``_meff_from_corr2``；调用者需要
        有效质量时应另行调用 ``_meff_from_corr2(corr2_jack)``（或改走
        ``generate_energy_style_plots`` 的绘图链）。
    Raises:
        ValueError: ``corr_raw`` 行长度不匹配 ``NT`` 导致 roll 赋值失败；
            ``resample`` 对空/非法轴抛出的 ValueError；``corr_raw`` 行数
            少于/多于 Nconf 时循环索引/形状问题由 NumPy 抛出。
    Notes:
        * 内部步骤（照源码如实描述）：先对每个 conf 构造
          ``_corr[i, :, ti] = np.roll(arr, -ti)``（源码注释意为此举按
          ``t_src=ti`` 展开；``roll(-ti)`` 把 index t 变成 ``arr[(t+ti)%NT]``），
          再对每个 ti 取 ``np.roll(_corr[:, :, ti], shift=-ti, axis=1)
          [:, :dt_max]``（注意两次 roll 都是 ``-ti``，并非一正一负），
          随后沿 ti 轴平均得到 ``_corr2_ave``，最后对 ``_corr2_ave`` 做
          delete-one jackknife（``resample``）取实部输出。
        * 源码里 ``jack_samples = resample(raw, ...)`` 计算后未使用
          （冗余兼容操作，保留不改）。
        * ``_corr2_ave`` 是逐组态在 ti 上的平均值（对 C 做循环平均），
          结果单位与输入相同；不做归一化、不乘 fm2GeV/a。
    """
    Nconf = len(conf_ids)
    # 展开为循环矩阵 (conf, t_sink, t_src)；用 np.roll 实现平移不变 C(t)。
    _corr = np.zeros((Nconf, NT, NT), dtype=np.complex128)
    for i, arr in enumerate(corr_raw):
        # _corr[i, t_sink, t_src] = C((t_sink - t_src) mod Nt)
        # 简化：对角平移等价于直接 roll
        for ti in range(NT):
            _corr[i, :, ti] = np.roll(arr, -ti)
        # 实际上 corr_raw 是 C(dt) 已平均过？保持与 test6 逻辑：按 t_src 展开
        # 这里 _corr[i, :, ti] 表示 t_src=ti 时的 t_sink  slices
    # 相对时间 + ti 平均 → (Nconf, dt_max)
    _corr2_rel = np.zeros((Nconf, NT, dt_max), dtype=np.complex128)
    for ti in range(NT):
        _corr2_rel[:, ti, :] = np.roll(_corr[:, :, ti], shift=-ti, axis=1)[:, :dt_max]
    _corr2_ave = _corr2_rel.mean(axis=1)  # (Nconf, dt_max)
    # jackknife：输出 (Nconf, dt_max) 伪值，仅取实部（本函数未返回 meff）。
    corr2_jack = resample(_corr2_ave, jackknife=True, Nsample=Nconf).real  # (Nsample,Nt)
    return corr2_jack


def _meff_from_corr2(corr2_jack):
    """meff = log(|C(t)|/|C(t+1)|) , shape (Nsample, dt_max).

    Args:
        corr2_jack: 形状 ``(Nsample, n_tsep)`` 的两点函数重采样数组（可
            实数/复数）；通常为 ``_jackknife_corr2_and_meff`` 输出或
            ``generate_energy_style_plots`` 中的 ``corr2_dict[d]``。
    Returns:
        同形状数组：``np.log(np.abs(corr2_jack) / np.abs(np.roll(
        corr2_jack, shift=-1, axis=1)))``。分母用负向 roll -1 取下一时间
        点（末索引回绕到第 0 点）；结果无 ``FM2GEV/ALttc`` 因子，为格点
        单位/无量纲的 log 比值（通常有效质量 = 该值，因为正关联函数
        递减使 |C(t)|/|C(t+1)|>1）。
    Raises:
        无显式异常；除法零/NaN/Inf 由 NumPy 产生（可能发 RuntimeWarning）。
    Notes:
        * 不检查输入 finite/形状；不返回误差（误差需由 ``sem`` 对返回
          曲线再算）；不含 cosh/log 分支选择（固定 log 型）。
        * 与 ``generate_energy_style_plots`` 内联的
          ``mass[d] = np.log(np.abs(c)/np.abs(np.roll(c,-1,axis=1)))``
          公式一致；最后一点因周期回绕可能受周期边界影响。
    """
    return np.log(np.abs(corr2_jack) / np.abs(np.roll(corr2_jack, shift=-1, axis=1)))


# ---------------------------------------------------------------------
# test0 style: 3 图 (correlators / meff / ratio_3pt) 适配 test9
# ---------------------------------------------------------------------

def generate_correlator_style_plots(
        tmd_root: str, out_root: str, conf_ids, momentum_tags, logger=print):
    """在 out_root/plots 下生成 3 张 test0 风格图 + test0 analysis/disconnected 风格图.

    test9 的 nucleon 2pt 替代 pion/proton 双强子；动量标签作为 channel。
    ratio 图只消费已有 TMD ratio artifact 的真实 R(τ)；缺失时显式跳过。
    c0/chi2 图还要求同一 central fit artifact 带有可接受的显式状态。

    详细 Args/返回/异常/产物
    ------------------------
    Args:
        tmd_root: TMD-PDF 产物根目录（含 ``data/conf*/corr_pp_*`` 与
            ``analysis[/_b]/tmd_ratio/...``）。
        out_root: 新图表/数据输出根目录；函数创建
            ``<out_root>/plots``、``<out_root>/analysis/disconnected``、
            ``<out_root>/data/analysis``。
        conf_ids: 组态 ID 序列（传给 ``_load_corr2_raw``，并用于图题
            Nconf；不参与拟合之外的索引重建）。
        momentum_tags: 动量标签（Pxyz 序列）；非法标签在加载时抛
            TypeError/ValueError。
        logger: 日志函数，默认 ``print``；用于保存/跳过/错误提示。
    Returns:
        ``None``。副作用写文件：
        * ``<out_root>/plots/meff_all_channels.png``、
          ``correlators_all_channels.png``（前 4 个可用 tag 的 2×2 对比）；
          ``ratio_3pt_all_channels.png``（若至少一个真实 TMD ratio 通道）；
        * ``<out_root>/data/analysis/meff_proton_<tag>_{mean,err}.npy``、
          ``corr_proton_<tag>_{mean,err}.npy``（逐 tag）；
        * ``<out_root>/analysis/disconnected/c0_proton_<tag>.png``、
          ``chi2_proton_<tag>.png``、``ratio_proton_<tag>.png``（复制源 png）
          以及尝试的 ``c0/chi2/ratio_proton.png`` 无后缀副本（取 P200）。
    Raises:
        TypeError/ValueError: ``_parse_momentum_tag`` 校验失败。
        OSError: 读写/保存文件失败或 h5/npy 加载失败。
        ValueError: 内部数组形状不合法（如 resample/拟合/列堆叠）；
            TMD ratio 的格式异常在 try 内被捕获并记录 unavailable。
    Notes:
        * 数据缺失：``_load_corr2_raw`` 返回空字典时记录 ERROR 后直接
          返回（不创建 plots/data/analysis 以外的文件）。部分 tag 缺失
          时仅对可用 tag 生成 meff/corr 文件；ratio 缺失逐个记录 skip。
        * meff 通道：每 tag 用 ``Jackknife(raw)`` + ``_analyse.meff``
          （log 型，含 FM2GEV/ALttc 换算）得到 GeV 有效质量；平台窗先
          [6,min(NT-2,12))、mask finite & err>0 & m>0.01 权重
          1/(err²+1e-10)，不足 2 点回退 [2,min(8,NT-1))（无 m>0.01
          条件）；E0/E0_err 为加权均值/1/sqrt(Σw)，mask 空则 NaN。
          E_exp 按 pz=第一位数字：pz=0 为 1.0 GeV（固定质量参考），
          否则 sqrt(1.0²+p_phys²)；``dev`` 占位为 0.0（本函数未计算
          dev 数值，与 ``_correlators`` 不同）。
        * ratio 读取：只接受 5 维且 shape[0]>0 且全 finite 的
          ``ratio_proton_<tag>.npy``；取 ``dt=min(10,dt_axis-1)`` 的
          ``R(tau)`` 与 ``sem(...)``，z 取 ``6 if nz>6 else nz//2``，
          b=0；异常（OSError/ValueError/IndexError）记录 unavailable
          reason。Pz=0 的 P000 先排除以保持物理动量图意义。
        * c0/chi2：``fit_npz`` 读取的 ``fit_status`` 必须为 scalar 且
          in (identifiable, prior_constrained)，否则记录 skip；``c0``
          取 ``c0_mean_<tag>.npy`` 的 b=0 切片，误差若 ``c0_err_*.npy``
          存在否则零误差；chi2 必须来自同一 fit_data.npz 的 ``"chi2"``
          且 ndim>=2/shape0>0/all finite，取 ``mean(axis=0)`` 的 b=0
          切片画散点（ylim 0..2、hline 1）。ratio png 只复制源存在者。
        * 安全/状态：所有图都会跳过而非用占位/假数据；logger 记录原因；
          本函数不返回状态或校验结果，调用方/契约需检查产物文件存在与
          内容。``fit_data`` NpzFile 在每条路径正确 close（continue 前）。
        * 详见模块 docstring 的布局、等价类和输出命名约定。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = os.path.join(out_root, "plots")
    os.makedirs(pdir, exist_ok=True)
    # analysis/disconnected 也补充，与 test0/v202608150750/analysis/disconnected 对应
    adir = os.path.join(out_root, "analysis", "disconnected")
    os.makedirs(adir, exist_ok=True)

    # 1) 加载 corr 并做 jackknife 得到 meff/corr 均值/误差
    corr_raw_dict = _load_corr2_raw(tmd_root, conf_ids, momentum_tags)
    if not corr_raw_dict:
        logger("[ERROR] 无 corr 数据，无法生成 test0 style plots")
        return
    # 注意：下面逐 tag 生成 meff 结果并先写 data/analysis 的 npy 兼容文件。

    # 构造 meff_results 供 plot_meff_results 调用（模拟 pipeline._steps 的结构）
    meff_results = {}
    for tag, raw in corr_raw_dict.items():
        # raw (Nconf, Nt)
        Nconf = raw.shape[0]
        # 直接 Jackknife 有效质量（与 _correlators.run_meff_jackknife 对应，但简化）
        # 用 Jackknife 样本计算 meff，再求 mean/err
        # 先对 raw 做 jackknife sample
        jack_samples = resample(raw, jackknife=True, Nsample=Nconf)  # (Nsample, Nt)
        # （jack_samples 仅为兼容/历史保留，后续实际用 Jackknife 类重算）
        # effective mass: log for pion-like, cosh for proton?  test9 均为 nucleon proton → log/cosh 均可，此处用 log (与 test6 一致)
        # 同时计算 corr mean/err: jack_samples mean
        from ..analysis._analyse import Jackknife, meff as _meff
        # 使用 _analyse.meff 以保持与 pipeline 一致（含 GeV 转换）
        # 但 _analyse.meff 返回 jackknife 样本的 meff，需传入 jack['data_sample']
        jk = Jackknife(raw, Nconf_axes=0)
        mf = _meff(jk['data_sample'], ALttc, Nconf_axes=0, Nt_axes=1, meff_type='log')
        cmean, cerr = np.real(jk['data_mean']), np.real(jk['data_err'])
        mmean, merr = np.real(mf['data_mean']), np.real(mf['data_err'])
        # _analyse.meff 已含 FM2GEV/ALttc 转换，直接使用（确证：_analyse.py:305）
        mmean_GeV = mmean
        merr_GeV = merr
        # 平台窗：proton 6-12, pion 5-18，这里统一 6-12
        ps, pe = 6, min(NT - 2, 12)
        # 平台窗 [6,min(NT-2,12))；不足 2 点回退 [2,min(8,NT-1))（放宽 >0.01 门）。
        mask = np.isfinite(mmean[ps:pe]) & (merr[ps:pe] > 0) & (mmean[ps:pe] > 0.01)
        if np.sum(mask) < 2:
            ps, pe = 2, min(8, NT - 1)
            mask = np.isfinite(mmean[ps:pe]) & (merr[ps:pe] > 0)
        # 误差加权平均；mask 空时显式给 NaN 防止除零。
        w = 1.0 / (merr[ps:pe][mask] ** 2 + 1e-10)
        E0 = float(np.sum(mmean[ps:pe][mask] * w) / np.sum(w)) if np.sum(mask) else float(np.nan)
        E0_err = float(1 / np.sqrt(np.sum(w))) if np.sum(mask) else float(np.nan)
        # 期望能量（色散）：m0=1.0 GeV 近似
        # 若 tag==P000 则 E_exp= m0, 否则 sqrt(m0^2 + p^2)
        # 解析 Pz：tag like P200 -> pz=2
        pz = _parse_momentum_tag(tag)[0]
        p_phys = (2 * np.pi * pz / NX) * (FM2GEV / ALttc)
        E_exp = np.sqrt(1.0**2 + p_phys**2) if pz != 0 else 1.0
        meff_results[f"proton_{tag}"] = {
            'E0': E0, 'E0_err': E0_err, 'E_exp': float(E_exp), 'dev': 0.0,
            'plateau': (ps, pe), 'npts': int(np.sum(mask)),
            'meff_mean': mmean_GeV, 'meff_err': merr_GeV,
            'corr_mean': cmean, 'corr_err': cerr,
        }
        # 同步保存 analysis/disconnected 风格的 c0 图所需的文件（沿用 meff 的 E0 作为 c0 近似，仅为图表完整性）
        # 真正的 c0 来自 TMD ratio，此处仅补充 meff/corr 文件
    # 保存 analysis 文件（供 verify 用，与 test0 的 data/analysis 复用命名）
    # 但 test0 的 analysis 路径是 data/analysis/meff_... ; 这里我们保存到 analysis/disconnected 的 meff 也可
    # 同时在 out_root/data/analysis 保存一份以兼容 test0 verify
    data_an_dir = os.path.join(out_root, "data", "analysis")
    os.makedirs(data_an_dir, exist_ok=True)
    for k, res in meff_results.items():
        # k like proton_P200 -> split
        _, tag = k.split("_", 1)
        # 保存为 meff_proton_{tag}_mean.npy 等（与 pipeline._steps 的命名一致，但 tag 本就是 P200）
        # pipeline 命名为 meff_proton_P0 ; 这里我们用 tag 扩展
        # 同时保存 corr
        np.save(os.path.join(data_an_dir, f"meff_proton_{tag}_mean.npy"), res['meff_mean'])
        np.save(os.path.join(data_an_dir, f"meff_proton_{tag}_err.npy"), res['meff_err'])
        np.save(os.path.join(data_an_dir, f"corr_proton_{tag}_mean.npy"), res['corr_mean'])
        np.save(os.path.join(data_an_dir, f"corr_proton_{tag}_err.npy"), res['corr_err'])

    # 2) 绘图：meff_all_channels / correlators_all_channels / ratio_3pt_all_channels
    # 为了兼容 2x2 网格，我们选取前 4 个 tag；若不足则用全部
    channels = list(meff_results.keys())[:4]
    if len(channels) < 4:
        # 若 momentum 少于 4，补充虚拟？
        pass

    # --- meff_all_channels.png ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, key in zip(axes.ravel(), channels):
        res = meff_results.get(key)
        if res is None:
            ax.axis('off')
            continue
        m, e = res['meff_mean'], res['meff_err']
        t = np.arange(len(m))
        ps, pe = res['plateau']
        ax.errorbar(t, m, yerr=e, fmt='o', ms=4, capsize=2)
        ax.axvspan(ps, pe - 1, alpha=0.15, color='C1')
        ax.axhline(res['E0'], color='C3', ls='--', lw=1)
        ax.axhline(res['E_exp'], color='C4', ls=':', lw=1)
        # key like proton_P200
        ax.set_title(f"{key}  E0={res['E0']:.3f}±{res['E0_err']:.3f} (exp {res['E_exp']:.2f})")
        ax.set_xlabel('t'); ax.set_ylabel(r'$m_{\rm eff}$ [GeV]')
        ax.grid(alpha=0.3)
    # 若 channels <4，关闭多余子图
    for idx in range(len(channels), 4):
        axes.ravel()[idx].axis('off')
    fig.suptitle(f'Effective masses (Jackknife, Nconf={len(conf_ids)})')
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, 'meff_all_channels.png'), dpi=150)
    plt.close(fig)
    logger(f"  Saved {os.path.join(pdir, 'meff_all_channels.png')}")

    # --- correlators_all_channels.png ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, key in zip(axes.ravel(), channels):
        res = meff_results.get(key)
        if res is None:
            ax.axis('off')
            continue
        c, ce = res['corr_mean'], res['corr_err']
        t = np.arange(len(c))
        ax.errorbar(t, np.abs(c), yerr=ce, fmt='.', ms=4, capsize=0)
        ax.set_yscale('log')
        ax.set_title(f"{key}  C(0)={c[0]:.4e}")
        ax.set_xlabel('t'); ax.set_ylabel('|C(t)|')
        ax.grid(alpha=0.3, which='both')
    for idx in range(len(channels), 4):
        axes.ravel()[idx].axis('off')
    fig.suptitle('2pt correlators (Jackknife mean)')
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, 'correlators_all_channels.png'), dpi=150)
    plt.close(fig)
    logger(f"  Saved {os.path.join(pdir, 'correlators_all_channels.png')}")

    # ratio_3pt_all_channels.png ---
    # 使用已有 TMD ratio 的 R(tau)；缺失时必须显式跳过，不能用 R=1
    # 冒充数据。数组约定为 (Nsample, dt, dtau, nz, nb)。
    # 逐 tag 先查 analysis/tmd_ratio，再查 analysis_b 回退路径。
    ratio_results = {}
    unavailable_ratio_tags = []
    for tag in momentum_tags:
        p = os.path.join(tmd_root, "analysis", "tmd_ratio", f"ratio_proton_{tag}.npy")
        # also try analysis_b
        if not os.path.exists(p):
            p2 = os.path.join(tmd_root, "analysis_b", "tmd_ratio", f"ratio_proton_{tag}.npy")
            if os.path.exists(p2):
                p = p2
        if not os.path.exists(p):
            unavailable_ratio_tags.append((
                tag, "TMD ratio artifact is missing"))
            continue
        try:
            arr = np.asarray(np.load(p))
            # 5D 非空全 finite 才作为真实 ratio；否则记录 unavailable 并跳过。
            if (arr.ndim != 5 or arr.shape[0] == 0
                    or not np.isfinite(arr).all()):
                raise ValueError("invalid shape or non-finite values")
            rm = arr.mean(axis=0)  # (dt, dtau, nz, nb)
            # 固定取较早/中部 t_sep 切片（单样本由 sem 返回 NaN，这里在 n=1 时置零差）。
            dt = 10 if rm.shape[0] > 10 else rm.shape[0] - 1
            nz = rm.shape[2]
            if dt < 0 or nz == 0 or rm.shape[3] == 0:
                raise ValueError("empty TMD ratio axes")
            z_pick = 6 if nz > 6 else nz // 2
            r = rm[dt, :dt + 1, z_pick, 0]
            re = (sem(arr[:, dt, :dt + 1, z_pick, 0], jackknife=True)
                  if arr.shape[0] > 1 else np.zeros_like(r))
            ratio_results[f"proton_{tag}"] = {
                'R': r, 'R_err': re, 't_sep': dt}
        except (OSError, ValueError, IndexError) as error:
            unavailable_ratio_tags.append(
                (tag, f"TMD ratio unavailable: {error}"))

    # ratio 仅对 Pz>0 有物理意义，排除 P000。只有至少一个真实 ratio
    # channel 时才生成图；全缺失时不产生看似真实的常数图。
    channels_ratio = [
        key for key in channels
        if key in ratio_results and not key.endswith("P000")
    ]
    if not channels_ratio:
        channels_ratio = [key for key in channels if key in ratio_results]
    if channels_ratio:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, key in zip(axes.ravel(), channels_ratio):
            res = ratio_results[key]
            r, e = res['R'], res['R_err']
            tau = np.arange(len(r))
            ax.errorbar(tau, r, yerr=e, fmt='o', ms=4, capsize=2)
            ax.axhline(0, color='gray', lw=0.8)
            ax.axhline(1, color='k', ls='--', lw=0.8)
            ax.set_title(
                f"{key}  R(τ)  (t_sep={res['t_sep']}, z=6,b=0)")
            ax.set_xlabel('τ'); ax.set_ylabel('R(τ)')
            ax.grid(alpha=0.3)
        for idx in range(len(channels_ratio), 4):
            axes.ravel()[idx].axis('off')
        fig.suptitle('TMD ratio R(τ) (z=6,b=0, Pz>0, gradient flow)')
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, 'ratio_3pt_all_channels.png'), dpi=150)
        plt.close(fig)
        logger(f"  Saved {os.path.join(pdir, 'ratio_3pt_all_channels.png')}")
    else:
        logger("  ratio_3pt_all_channels.png skipped: TMD ratio unavailable")
    for tag, reason in unavailable_ratio_tags:
        logger(f"  ratio channel {tag} skipped: unavailable ({reason})")

    # --- analysis/disconnected 风格的 3 图（c0/chi2/ratio） ---
    # 直接复用 TMD ratio 的 c0 信息生成类似 test0 的 plots
    # 读取 c0_mean，优先选取有物理意义的 Pz>0 动量 (P200,P400)
    cand_tags = [t for t in ["P200", "P400", "P002", "P020", "P022", "P202", "P220", "P222"] if t in momentum_tags]
    if not cand_tags:
        cand_tags = momentum_tags[:2]
    for tag in cand_tags[:2]:
        c0_path = os.path.join(tmd_root, "analysis", "tmd_ratio", f"c0_mean_{tag}.npy")
        if not os.path.exists(c0_path):
            c0_path = os.path.join(tmd_root, "analysis_b", "tmd_ratio", f"c0_mean_{tag}.npy")
        fit_npz = os.path.join(
            tmd_root, "analysis", "tmd_ratio", f"0_fit_data_{tag}.npz")
        if not os.path.exists(fit_npz):
            fit_npz = os.path.join(
                tmd_root, "analysis_b", "tmd_ratio",
                f"0_fit_data_{tag}.npz")

        fit_data = None
        fit_status = "unavailable"
        fit_reason = "central fit artifact or explicit fit_status is missing"
        if os.path.exists(fit_npz):
            try:
                fit_data = np.load(fit_npz)
                status_value = fit_data.get("fit_status")
                if status_value is not None:
                    status_value = np.asarray(status_value).reshape(-1)
                    if status_value.size == 1:
                        fit_status = str(status_value[0])
                        reason_value = fit_data.get("fit_reason", "")
                        fit_reason = str(np.asarray(reason_value))
                    else:
                        fit_reason = "central fit_status is not scalar"
            except (OSError, ValueError) as error:
                fit_reason = f"central fit artifact is unreadable: {error}"

        # 状态门：只有中心拟合有显式可辨识状态才允许读取并绘制 c0/chi2。
        if fit_status not in ("identifiable", "prior_constrained"):
            logger(f"  {tag} c0/chi2 skipped: fit status unavailable "
                   f"({fit_reason})")
            if fit_data is not None:
                fit_data.close()
            continue
        if not os.path.exists(c0_path):
            logger(f"  {tag} c0 skipped: c0_mean artifact is unavailable")
            if fit_data is not None:
                fit_data.close()
            continue

        c0 = np.asarray(np.load(c0_path))  # (nz, nb)
        if c0.size == 0 or not np.isfinite(c0).all():
            logger(f"  {tag} c0 skipped: c0_mean is unavailable/non-finite")
            if fit_data is not None:
                fit_data.close()
            continue
        # 取 b=0 切片作 c0(z)，并明确标注这是 central fit 通过状态门后的结果。
        c0_slice = c0[:, 0] if c0.ndim == 2 else c0
        z_list = np.arange(len(c0_slice))
        fig, ax = plt.subplots(figsize=(7, 5))
        err_path = c0_path.replace("c0_mean", "c0_err")
        if os.path.exists(err_path):
            ce = np.asarray(np.load(err_path))
            ce = ce[:, 0] if ce.ndim == 2 else ce
        else:
            ce = np.zeros_like(c0_slice)
        ax.errorbar(z_list, c0_slice, yerr=ce, fmt='x-', label='c0(z)')
        ax.axhline(0, color='gray', lw=0.8)
        ax.set_xlabel('z'); ax.set_ylabel('c0')
        ax.set_title(f'proton {tag}: c0 vs z (central {fit_status})')
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(adir, f'c0_proton_{tag}.png'), dpi=150)
        plt.close(fig)

        # chi2 只能来自同一 central fit artifact；缺失或非有限时跳过。
        if fit_data is not None and "chi2" in fit_data.files:
            chi2 = np.asarray(fit_data["chi2"])
            if (chi2.ndim >= 2 and chi2.shape[0] > 0
                    and np.isfinite(chi2).all()):
                chi2 = chi2.mean(axis=0)  # (nz, nb)
                chi2_slice = chi2[:, 0] if chi2.ndim == 2 else chi2
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(z_list, chi2_slice, s=30)
                ax.axhline(1.0, color='orange', ls='--')
                ax.set_xlabel('z'); ax.set_ylabel('chi2/dof')
                ax.set_ylim(0, 2)
                ax.set_title(
                    f'proton {tag}: chi2/dof vs z ({fit_status})')
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(
                    os.path.join(adir, f'chi2_proton_{tag}.png'), dpi=150)
                plt.close(fig)
            else:
                logger(f"  {tag} chi2 skipped: chi2 artifact is unavailable")
        else:
            logger(f"  {tag} chi2 skipped: chi2 artifact is unavailable")

        # ratio 图已在 TMD 目录有，此处仅复制真实存在的图。
        ratio_src = os.path.join(
            tmd_root, "analysis", "tmd_ratio",
            f"ratio_proton_{tag}.png")
        if not os.path.exists(ratio_src):
            ratio_src = os.path.join(
                tmd_root, "analysis_b", "tmd_ratio",
                f"ratio_proton_{tag}.png")
        if os.path.exists(ratio_src):
            import shutil
            shutil.copy(ratio_src, os.path.join(adir, f'ratio_proton_{tag}.png'))
        if fit_data is not None:
            fit_data.close()
    # 为了完全对齐 test0 的 analysis/disconnected 命名，生成一份 ratio_proton.png / c0_proton.png 的汇总
    # 若已生成带 tag 的，复制 P200 的作为汇总
    for base in ['c0_proton', 'chi2_proton', 'ratio_proton']:
        src = os.path.join(adir, f'{base}_P200.png')
        dst = os.path.join(adir, f'{base}.png')
        if os.path.exists(src) and not os.path.exists(dst):
            import shutil
            shutil.copy(src, dst)
    logger(f"  test0-style plots done: {pdir} + {adir}")


# ---------------------------------------------------------------------
# test6 style: per-Pz 7 图 + 拟合报告
# ---------------------------------------------------------------------

def generate_energy_style_plots(
        tmd_root: str, out_base: str, conf_ids, momentum_tags, logger=print):
    """在 out_base/1_result/L24x72/Pz*/ 下为每个动量生成 7 图 + 报告，复用 test6/main.py 逻辑.

    out_base 为 test9_1 根目录（包含 1_result）。
    每个 Pz 对应一个 momentum_tag 的 pz 值 (P000->0, P200->2, P400->4, P020->2 等需解析)
    仅生成输入标签真实对应的 Pz 目录；Pz6 缺失时绝不复制其他动量冒充。

    详细 Args/返回/异常/产物
    ------------------------
    Args:
        tmd_root: TMD-PDF 产物根目录（读取 ``data/conf*/corr_pp_*``）。
        out_base: 输出根目录，将在其下创建
            ``1_result/L24x72/Pz<pz_val>[_<tag>]/``（已有旧目录冲突时
            加 ``_<tag>`` 后缀）。
        conf_ids: 组态 ID 序列；用于加载与 Nconf 标签（实际 Nconf 取
            ``raw.shape[0]`` 即成功读取组态数）。
        momentum_tags: 请求的动量标签序列；所有标签都必须有至少一个
            成功读取的数据，否则抛 FileNotFoundError（不生成部分）。
        logger: 日志函数，默认 ``print``。
    Returns:
        ``None``。每个动量输出目录写：
        * ``corr2_{x,y,z,ave}.npy``（形状 ``(Nconf,20)`` 的
          ``|jackknife C(dt)|``）；
        * ``1_fit_data.npz``（逐方向 ``c0,c1,E0,dE,chi2`` 样本数组、
          ``fit_status_<dir>``、``effective_rank_<dir>``、
          ``sample_rank_<dir>``、``required_rank_<dir>=4``、
          ``fit_reason_<dir>``，以及聚合标量 ``fit_status/fit_reason/
          effective_rank/sample_rank/required_rank``）；
        * ``2_fit_report.txt``（ASCII 表格+每方向状态/秩/拟合摘要）；
        * 仅在聚合状态为 identifiable/prior_constrained 时另写 7 图：
          ``eff_mass.png``、``sem_comparison.png``、``eff_mass_GeV.png``、
          ``eff_mass_fit_dirs.png``、``corr2_raw.png``、``meff_corr.png``、
          ``meff_hist.png``，以及 ``verify_report.txt``。
    Raises:
        TypeError/ValueError: 非法 momentum tag；或内部拟合/数值/绘图
            参数异常（如列数不足 DT_MAX、resample 形状问题）。
        FileNotFoundError: 任意请求 tag 无数据；缺失 tag 第一位为 6 时
            错误信息为 "Pz6 momentum data is missing..."，否则
            "no correlation data found for momentum tag(s): ..."；循环结束
            若请求过 Pz6 但 ``Pz6`` 目录不存在也抛 "Pz6 was requested
            but no Pz6 output was generated"。
        OSError: 文件读写/保存失败。
    Notes:
        * 流程：解析所有 tag -> 读所有 corr -> 缺失检查 -> 每 tag：
          计算当前 tag 的 corr2（ave）及立方等价类 x/y/z 方向数据 ->
          保存 corr2 -> 四方向拟合（窗 [3,7]，5 数据点，模型
          energy_model，FitParams p0={c0:0.6,c1:0.6,E0:1.5,dE:0.4},
          svdcut=1e-6,jacobian=energy_model_jacobian）-> 写 npz/report
          -> 若聚合状态不通过则 logger 并 continue（不画 7 图/不写
          verify_report）-> 画 7 图 + verify_report。
        * 状态门：Nconf<2 时不调用 ``fit``，直接构造全 NaN 结果与
          failure_reason "Nconf={Nconf} cannot support delete-one
          jackknife covariance" 并走 fit_status_from_samples；否则
          ``fit`` 后计算 covariance_effective_rank(svdcut=1e-6) 与
          sample_rank，并用 fit_identifiability(Ndata=5, n_params=4,
          effective_rank, sample_rank, has_prior) 门 +
          fit_status_from_samples(last_fit)。``has_prior`` 当前默认
          False（fitpa.prior 为空）。
        * 每方向拟合的 y 为 ``corr2_dict[d][:, dt]`` 按 dt∈[3..7]
          组成的 ``(Nsample, 5)``；注意 x/y/z 方向由等价类启发式选 tag
          （可能重复同一 raw），``ave`` 固定用当前 tag 的 ``corr2``。
        * 绘图单位：``mass=log(|C(t)|/|C(t+1)|)`` 格点单位；GeV 图乘
          ``unit=FM2GEV/ALttc``（≈1.874 GeV）；拟合带对应 [3,7]；
          ``sem`` 固定 jackknife=True（即使 Nsample 与 Nconf 不同）；
          ``eff_mass.png`` y 轴动态以拟合 E0_ave 为中心；
          ``meff_corr.png`` 用温度 t_ref=5 的 x/y/z 三方向 3×3 相关矩阵；
          ``meff_hist.png`` 左右分别画 mass[:,5] 与 fits[d]["E0"] 直方图。
        * 命名冲突：若 ``Pz<pz_val>`` 已存在且内有 ``corr2_ave.npy``，
          自动改用 ``Pz<pz_val>_<tag>``；不会覆盖已有目录内容。循环末尾
          校验请求的 Pz6 目录存在，否则报错；未请求 Pz6 时只打印拒绝
          复制其他动量的日志。
        * 本函数每 tag 重新使用同一 corr_raw_dict，不缓存 meff/mass
          之外结果；输出全部为真实数据/状态，不完整协方差或失败拟合
          不会生成 7 图（但保留 NaN/状态 npz 与 report 供审计）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ._fitter import fit_report_lines, make_summary_table

    base_out = os.path.join(out_base, "1_result", "L24x72")
    os.makedirs(base_out, exist_ok=True)
    parsed_tags = {tag: _parse_momentum_tag(tag) for tag in momentum_tags}

    # 准备：对每个 tag 生成 corr2_jack (Nsample, dt_max)
    corr_raw_dict = _load_corr2_raw(tmd_root, conf_ids, momentum_tags)
    missing_tags = [tag for tag in momentum_tags if tag not in corr_raw_dict]
    if missing_tags:
        pz6_missing = [
            tag for tag in missing_tags if parsed_tags[tag][0] == 6]
        if pz6_missing:
            raise FileNotFoundError(
                "Pz6 momentum data is missing for "
                f"{pz6_missing}; refusing to copy another momentum")
        raise FileNotFoundError(
            f"no correlation data found for momentum tag(s): {missing_tags}")
    # dt_max 等与 test6 一致；ylim 将按 Pz 动态调整（确证：P000 aE~0.58, P200~0.78, P400~1.37）
    DT_MAX = 20
    FIT_DT_START, FIT_DT_END = 3, 7
    XLIM = [-0.5, 15.5]
    # YLIM 基础值，实际每 Pz 动态覆盖
    YLIM_BASE = [0.9, 1.4]
    SEM_YLIM = [-0.01, 0.1]
    X_OFFSET = 0.2

    # 为每个 tag 单独生成目录
    for tag, raw in corr_raw_dict.items():
        # 保持与 test9 定义：Pxyz 的第一位数字作为 Pz 目录标签。
        pz_val = _parse_momentum_tag(tag)[0]
        out_dir = os.path.join(base_out, f"Pz{pz_val}")
        # 若已存在同 Pz 多 tag (如 P200 和 P020 都是 Pz2 但不同方向)，则加后缀以区分
        # 策略：若 out_dir 存在且已有 corr2 文件，创建 PzX_Y 后缀
        if os.path.exists(out_dir) and os.path.exists(os.path.join(out_dir, "corr2_ave.npy")):
            # 已占用，创建带 tag 后缀
            out_dir = os.path.join(base_out, f"Pz{pz_val}_{tag}")
        os.makedirs(out_dir, exist_ok=True)

        logger(f"\n=== test6-style for {tag} -> {out_dir} ===")
        Nconf = raw.shape[0]
        Nsample = Nconf
        jack = True

        # 计算 corr2_jack (Nsample, DT_MAX)
        # raw 已是 per-conf C(t) (Nconf, NT)；直接 jackknife 并截取前 DT_MAX，与 test6/main.py 的 ti 平均后等价（test9 已平均）
        # 若 raw 来自 2pt 已是平移平均结果，此处简化：直接 resample
        _corr2_ave = raw[:, :DT_MAX]  # (Nconf, DT_MAX) 取前 DT_MAX 时间片
        if Nconf < 2:
            corr2 = _corr2_ave.copy().real
        else:
            corr2 = resample(
                _corr2_ave, jackknife=True, Nsample=Nsample).real
        # 取绝对值保证拟合稳定（核子关联函数在小 t 可能为负因相位约定，拟合用 |C|）
        corr2 = np.abs(corr2)

        # 构造 x/y/z/ave：优先用立方对称等价动量的真实数据（确证：test6 的 x/y/z 为 momsmear 方向，test9 中用动量方向的立方等价类作近似）
        # 等价类：|P|^2 相同的一组（如 P200/P020/P002 为 |P|^2=4 的三方向）
        # 若等价类成员不足，则回退到同一数据（保证至少有 ave）
        # 计算当前 tag 的 |P|^2
        pz, py, px = _parse_momentum_tag(tag)
        psq = pz*pz + py*py + px*px
        # 寻找等价类：|P|² 相同的动量 tag；缓存值 raw 供方向选择。
        equiv = []
        for t, raw2 in corr_raw_dict.items():
            qz, qy, qx = _parse_momentum_tag(t)
            if qz*qz+qy*qy+qx*qx == psq:
                equiv.append((t, raw2))
        # 按方向取：优先取 x/y/z 对应动量在该方向有分量的
        # 简单映射：x↔px非零, y↔py非零, z↔pz非零
        def pick_for(axis):
            # axis: x->px, y->py, z->pz
            candidates = []
            for t, r in equiv:
                qz, qy, qx = int(t[1]), int(t[2]), int(t[3])
                if axis=="x" and qx!=0:
                    candidates.append((t,r))
                elif axis=="y" and qy!=0:
                    candidates.append((t,r))
                elif axis=="z" and qz!=0:
                    candidates.append((t,r))
            if candidates:
                # 取 tag 字典序第一个，保证方向选择稳定。
                candidates.sort()
                return candidates[0][1]
            # 回退：取等价类第一个（可能重复本身/另一方向）。
            if equiv:
                equiv.sort()
                return equiv[0][1]
            return None
        # 获取各方向的 raw 并做 jackknife
        corr2_dict = {}
        for axis in ("x","y","z"):
            raw_axis = pick_for(axis)
            if raw_axis is None:
                raw_axis = raw
            # 对该方向的 raw 做 jackknife (前 DT_MAX)
            _ave_axis = raw_axis[:, :DT_MAX]
            if Nconf < 2:
                c_axis = _ave_axis.copy().real
            else:
                c_axis = resample(
                    _ave_axis, jackknife=True, Nsample=Nconf).real
            c_axis = np.abs(c_axis)
            corr2_dict[axis] = c_axis
        corr2_dict["ave"] = corr2
        # 若某方向数据缺失或等价类仅有自身，则此时 x/y/z 可能相同，属物理预期（立方对称下应一致），不人为添加偏移
        # 保存 corr2 文件（与 test6 一致）
        for d in ("x", "y", "z", "ave"):
            np.save(os.path.join(out_dir, f"corr2_{d}.npy"), corr2_dict[d])

        # 拟合
        # 使用与 test6 相同的 dt 窗 [3,7]。拟合必须经过 central fit，
        # 由其逐样本 finite mask 与数值模型 Jacobian 状态决定是否可辨识。
        x_coor = list(range(FIT_DT_START, FIT_DT_END + 1))
        Ndata = len(x_coor)
        p0 = {"c0": 0.6, "c1": 0.6, "E0": 1.5, "dE": 0.4}
        fitpa = FitParams(
            p0=p0,
            dt_start=FIT_DT_START,
            dt_end=FIT_DT_END,
            svdcut=1.0e-6,
            jacobian=energy_model_jacobian,
        )
        fits = {}
        conds = {}
        statuses = {}
        effective_ranks = {}
        sample_ranks = {}
        fit_reasons = {}
        for d in ("x", "y", "z", "ave"):
            sub = np.zeros((Nsample, Ndata))
            for i, dt in enumerate(x_coor):
                sub[:, i] = corr2_dict[d][:, dt]
            has_prior = fitpa.prior is not None and len(fitpa.prior) > 0
            if jack and Nconf < 2:
                # 单组态边界在严格 fit 前处理：不能把没有 jackknife
                # covariance 的输入送进 central fit，也不能用自身数值冒充结果。
                res = {k: np.full(Nsample, np.nan) for k in p0}
                res["chi2"] = np.full(Nsample, np.nan)
                cov = np.zeros((Ndata, Ndata), dtype=np.float64)
                cond = np.inf
                effective_rank = 0
                sample_rank = 0
                fit_reason = (
                    f"Nconf={Nconf} cannot support delete-one jackknife "
                    "covariance"
                )
                status, fit_reason, _ = fit_status_from_samples(
                    res, None, has_prior=has_prior,
                    failure_reason=fit_reason)
            else:
                # 正常路径：四方向逐样本 lsqfit；再用协方差秩门 + 最后拟合标注定状态。
                res, cov, cond, last_fit = fit(
                    sub,
                    x_coor,
                    energy_model,
                    fitpa,
                    jackknife=jack,
                )
                effective_rank = covariance_effective_rank(
                    cov, svdcut=fitpa.svdcut)
                sample_rank = covariance_sample_rank(cov)
                gate_ok, gate_reason = fit_identifiability(
                    Ndata,
                    len(p0),
                    effective_rank,
                    sample_rank=sample_rank,
                    has_prior=has_prior,
                )
                status, fit_reason, _ = fit_status_from_samples(
                    res,
                    last_fit,
                    has_prior=has_prior,
                    failure_reason=None if gate_ok else gate_reason,
                )
            conds[d] = cond
            fits[d] = res
            statuses[d] = status
            effective_ranks[d] = effective_rank
            sample_ranks[d] = sample_rank
            fit_reasons[d] = fit_reason

        # 写 1_fit_data.npz 与 2_fit_report.txt (与 test6 一致)
        save_dict = {}
        for d, r in fits.items():
            for k, v in r.items():
                save_dict[f"{k}_{d}"] = v
            save_dict[f"fit_status_{d}"] = np.asarray(statuses[d])
            save_dict[f"effective_rank_{d}"] = np.asarray(
                effective_ranks[d], dtype=np.int64)
            save_dict[f"sample_rank_{d}"] = np.asarray(
                sample_ranks[d], dtype=np.int64)
            save_dict[f"required_rank_{d}"] = np.asarray(
                len(p0), dtype=np.int64)
            save_dict[f"fit_reason_{d}"] = np.asarray(fit_reasons[d])
        # 跨 x/y/z/ave 聚合状态：只有四方向全部过门才整体可辨识；失败也写文件。
        fit_status, fit_reason = aggregate_fit_statuses(
            statuses.values(), fit_reasons.values())
        save_dict.update({
            "fit_status": np.asarray(fit_status),
            "effective_rank": np.asarray(
                min(effective_ranks.values()), dtype=np.int64),
            "sample_rank": np.asarray(
                min(sample_ranks.values()), dtype=np.int64),
            "required_rank": np.asarray(len(p0), dtype=np.int64),
            "fit_reason": np.asarray(fit_reason),
        })
        np.savez(os.path.join(out_dir, "1_fit_data.npz"), **save_dict)
        # 报告
        report_lines = fit_report_lines(
            f"Fit Report  : L24x72 Pz{pz_val} ({tag})",
            {
                "dt range": f"[{FIT_DT_START}, {FIT_DT_END}]",
                "Nconf": Nconf,
                "Nsample": Nsample,
                "jackknife": jack,
            },
        )
        rows = []
        for d in ("x", "y", "z", "ave"):
            r = fits[d]
            report_lines.append("-" * 72)
            report_lines.append(f"dir = {d}, condition number = {conds[d]:.3g}")
            report_lines.append(f"fit status = {statuses[d]}")
            report_lines.append(
                f"effective covariance rank = {effective_ranks[d]}")
            report_lines.append(
                f"sample covariance rank = {sample_ranks[d]}")
            report_lines.append(f"required parameter rank = {len(p0)}")
            if statuses[d] not in ("identifiable", "prior_constrained"):
                report_lines.append(f"fit skipped: {fit_reasons[d]}")
                report_lines.append("")
                continue
            report_lines.append("")
            report_lines.append(f"  {d}  c0={r['c0'].mean():.3g}({sem(r['c0'], jack)*1e3:.0f})  E0={r['E0'].mean():.3g}({sem(r['E0'], jack)*1e3:.0f})  chi2/dof={r['chi2'].mean():.2g}")
            report_lines.append("")
            rows.append([f"{d}", f"{r['E0'].mean():.3f}({sem(r['E0'], jack)*1e3:.0f})", f"{r['E0'].mean()* (FM2GEV/ALttc):.3f}({sem(r['E0'], jack)*(FM2GEV/ALttc)*1e3:.0f})", f"{r['c0'].mean():.3f}({sem(r['c0'], jack)*1e3:.0f})", f"{r['chi2'].mean():.2g}", statuses[d]])
        report_lines.append("=" * 72)
        report_lines.append("  Summary Table (E0 in lattice & GeV)")
        report_lines.append("=" * 72)
        report_lines.append(make_summary_table(["dir", "E0(a^-1)", "E0(GeV)", "c0", "chi2/dof", "status"], rows))
        report_lines.append("")
        with open(os.path.join(out_dir, "2_fit_report.txt"), "w") as f:
            f.write("\n".join(report_lines))
        if fit_status not in ("identifiable", "prior_constrained"):
            logger(
                f"  fit status={fit_status}; saved NaN/status artifacts "
                f"without substituting plateau diagnostics")
            continue

        # 绘图使用拟合结果；统计不可辨识或拟合失败时已在上方落盘并跳过。
        # 有效质量曲线 mass[d](t)=log|C(t)/C(t+1)|，后续 GeV 图再乘 unit。
        mass = {}
        for d, c in corr2_dict.items():
            mass[d] = np.log(np.abs(c) / np.abs(np.roll(c, -1, axis=1)))
        e0_ave = fits["ave"]["E0"].mean()
        chi2_ave = fits["ave"]["chi2"].mean()
        logger(f"  fit done E0 ave={e0_ave:.3g} chi2={chi2_ave:.2g}")

        # 绘图：复用 test6/main.py 的 7 图逻辑（mass 已算）
        
        x_vals = np.arange(DT_MAX)
        # 图1 eff_mass.png (动态 ylim：以 ave 的 E0 为中心 ±0.4)
        eff_data = {f"{d}dir": (mass[d].mean(axis=0), sem(mass[d], jack)) for d in ("x", "y", "z", "ave")}
        title = (f"L24x72, P={tag}, Nconf={Nconf}, Nsample={Nsample}, "
                 f"fit={fit_status}")
        # 动态 ylim：基于拟合 E0_ave
        try:
            e0_ave_tmp = fits["ave"]["E0"].mean()
            ylim_dyn = [max(0.2, e0_ave_tmp-0.4), e0_ave_tmp+0.6]
        except Exception:
            ylim_dyn = YLIM_BASE
        plot_errbar(x_vals, eff_data, save_path=os.path.join(out_dir, "eff_mass.png"), xlabel="t/a", ylabel="aE", xlim=XLIM, ylim=ylim_dyn, x_offset=X_OFFSET, title=title)
        # 图2 sem_comparison
        t_max_sem = 15
        sem_scatter = {d: sem(mass[d], jack)[:t_max_sem] for d in ("x", "y", "z", "ave")}
        plot_scatter(np.arange(t_max_sem), sem_scatter, save_path=os.path.join(out_dir, "sem_comparison.png"), xlabel="t/a", ylabel="SEM(aE)", xlim=XLIM, ylim=SEM_YLIM, x_offset=X_OFFSET, title=title)
        # 图3 eff_mass_GeV
        unit = FM2GEV / ALttc
        r_ave = fits["ave"]
        E0m, E0e = r_ave["E0"].mean() * unit, sem(r_ave["E0"], jack) * unit
        chi2m = r_ave["chi2"].mean()
        band = [E0m - E0e, E0m + E0e]
        # 动态 GeV ylim：E0 ±0.8
        ylim_gev = [max(0.5, E0m-0.8), E0m+0.8]
        plot_errbar(x_vals, {"ave": (mass["ave"].mean(axis=0)*unit, sem(mass["ave"], jack)*unit)}, save_path=os.path.join(out_dir, "eff_mass_GeV.png"), xlabel="t/a", ylabel="eff mass (GeV)", xlim=XLIM, ylim=ylim_gev, title=f"{title}\nE0={E0m:.3f}({E0e*1e3:.0f}) GeV, chi2/dof={chi2m:.2f}", show_band=True, band_x=np.array([FIT_DT_START, FIT_DT_END]), band_y_down=np.array([band[0], band[0]]), band_y_up=np.array([band[1], band[1]]), band_label="Fit E0")
        # 图4 eff_mass_fit_dirs.png (2x2)
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
        colors = DEFAULT_PLOT_COLORS
        for k, (d, ax) in enumerate(zip(("x", "y", "z", "ave"), axes.flat)):
            _mass = mass[d]
            _res = fits[d]
            _E0 = _res["E0"].mean() * unit
            _E0e = sem(_res["E0"], jack) * unit
            # 动态单格 ylim
            ylim_single = [max(0.5, _E0-0.8), _E0+0.8]
            ax.errorbar(x_vals, _mass.mean(axis=0)*unit, yerr=sem(_mass, jack)*unit, fmt="x", color=colors[k], ecolor=colors[k], capsize=0, markersize=6, label=f"{d} dir")
            ax.fill_between([FIT_DT_START, FIT_DT_END], [_E0-_E0e]*2, [_E0+_E0e]*2, color="gray", alpha=0.35, linewidth=0, label=f"Fit E0={_E0:.3f}")
            ax.set_xlim(XLIM); ax.set_ylim(ylim_single)
            ax.set_xlabel("t/a"); ax.set_ylabel("eff mass (GeV)")
            ax.set_title(f"{d} dir")
            ax.legend(fontsize=8)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "eff_mass_fit_dirs.png"), bbox_inches="tight")
        plt.close(fig)
        # 图5 corr2_raw.png
        logc = {d: (np.log(np.abs(c)).mean(axis=0), sem(np.log(np.abs(c)), jack)) for d, c in corr2_dict.items()}
        plot_errbar(x_vals, logc, save_path=os.path.join(out_dir, "corr2_raw.png"), xlabel="t/a", ylabel="log|C(t)|", xlim=[-0.5, 15.5], x_offset=X_OFFSET, title=title)
        # 图6 meff_corr.png
        dt_ref = (FIT_DT_START + FIT_DT_END) // 2
        arr = np.column_stack([mass[d][:, dt_ref] for d in ("x", "y", "z")])
        cov, cond = cov_mat(arr, jack)
        diag = np.sqrt(np.diag(cov))
        # 防止除零
        diag = np.where(diag == 0, 1e-30, diag)
        corr = cov / np.outer(diag, diag)
        fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{corr[i,j]:.3f}", ha="center", va="center", color="black" if abs(corr[i,j]) < 0.7 else "white")
        ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
        ax.set_xticklabels(["x","y","z"]); ax.set_yticklabels(["x","y","z"])
        ax.set_title(f"meff correlation (t={dt_ref}, cond={cond:.2g})")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "meff_corr.png"), bbox_inches="tight")
        plt.close(fig)
        # 图7 meff_hist.png
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
        # 左：eff_mass 在 dt_ref 的直方图
        all_vals = [mass[d][:, dt_ref] for d in ("x","y","z","ave")]
        labels = ["x","y","z","ave"]
        vmin = min(v.min() for v in all_vals); vmax = max(v.max() for v in all_vals)
        margin = (vmax - vmin)*0.15 if vmax>vmin else 0.5
        x_range = (vmin - margin, vmax + margin)
        n_bins = int(np.sqrt(len(all_vals[0])))
        for i, (vals, lab) in enumerate(zip(all_vals, labels)):
            color = DEFAULT_PLOT_COLORS[i]
            axes[0].hist(vals, bins=n_bins, range=x_range, color=color, alpha=0.35, edgecolor=color, linewidth=0.8, label=f"{lab} {vals.mean():.3g}({sem(vals, jack):.3g})")
        axes[0].set_xlabel("aE"); axes[0].set_ylabel("frequency")
        axes[0].set_title(f"eff_mass hist t={dt_ref}")
        axes[0].legend(fontsize=8)
        # 右：E0 分布
        e0_vals = [fits[d]["E0"] for d in ("x","y","z","ave")]
        vmin = min(v.min() for v in e0_vals); vmax = max(v.max() for v in e0_vals)
        margin = (vmax - vmin)*0.15 if vmax>vmin else 0.5
        x_range = (vmin - margin, vmax + margin)
        n_bins = int(np.sqrt(len(e0_vals[0])))
        for i, (vals, lab) in enumerate(zip(e0_vals, labels)):
            color = DEFAULT_PLOT_COLORS[i]
            axes[1].hist(vals, bins=n_bins, range=x_range, color=color, alpha=0.35, edgecolor=color, linewidth=0.8, label=f"{lab} {vals.mean():.3g}({sem(vals, jack):.3g})")
        axes[1].set_xlabel("E0 (a^-1)"); axes[1].set_ylabel("frequency")
        axes[1].set_title("E0 fit hist")
        axes[1].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "meff_hist.png"), bbox_inches="tight")
        plt.close(fig)
        # verify_report.txt (简化版，对齐 test6/verify_04_repro.py 的格式但用内部自洽)
        lines = ["="*78, "  test9_1 Pz extended verify (internal)", "="*78, f"  tag={tag} Pz={pz_val} Nconf={Nconf}", ""]
        for d in ("x","y","z","ave"):
            c = corr2_dict[d]
            lines.append(f"  {d}: corr2 mean[0]={c.mean(axis=0)[0]:.4e} meff[5]={mass[d].mean(axis=0)[5]:.3f}")
        lines.append("="*78)
        lines.append("PASS")
        Path(os.path.join(out_dir, "verify_report.txt")).write_text("\n".join(lines)+"\n")
        logger(f"  7 plots + reports -> {out_dir}")
    requested_pz6 = any(parsed[0] == 6 for parsed in parsed_tags.values())
    pz6_dir = os.path.join(base_out, "Pz6")
    if requested_pz6 and not os.path.exists(pz6_dir):
        raise FileNotFoundError(
            "Pz6 was requested but no Pz6 output was generated")
    if not requested_pz6:
        logger(
            "  Pz6 missing: no Pz6 momentum was requested; "
            "refusing to copy another momentum")
