"""
本征模压缩与 Ω 加速张量、Blending BI 异常筛选（蒸馏 Nev 降维）
=================================================================

模块定位
--------
本模块是 ``pyqcd.vertex`` 的“本征矢空间降维/重加权”层，整合
``refer/sush/lqcddb/src/lqcddb/eigvectors/vector.py``（vector_creator）
的逻辑，语义等价重构为函数式 API 并增加可复现随机种子（不 import
``refer``）。它解决蒸馏计算中 Nev（本征矢数）过大导致顶点/2pt 显存与
耗时过高的问题（例如 vertex conf6250 GPU 36s、2pt 峰值 570MB 的扩规模
增强项），同时提供 Ω 权重张量（方差压缩）和 Blending BI 异常向量剔除。

特征向量布局与数学约定
----------------------
* 特征向量默认布局 ``(Nev, Nz, Ny, Nx, Nc)``（尾随空间+颜色维任意；
  所有操作把第 0 轴视为本征矢/模式轴，把其余展平为体素数 ``V``：
  ``_flatten_vol`` → ``(N, V)``，``V = Nz*Ny*Nx*Nc``；动量顺序
  ``[pz,py,px]`` 与之配套）。Nc 不参与分组。
* 内积约定 ``⟨a,b⟩ = Σ_v a_v* b_v``（第一向量取复共轭）；两组向量的
  交叉 Gram ``C_ij = Σ_v init_i(v)* test_j(v)``。
* 正交归一判定：``G = V V†``（``G_nm = Σ_v vec_n(v) vec_m*(v)``，
  与内积共轭方向互为转置；对角/模长/非对角绝对值相同），要求
  ``|diag(G)-1| < tol``（可选）且 ``|offdiag(G)| < tol``。
* **分组约定**（lqcddb reshape 语义）：
  - ``Ctype='I'``：交错流分组，组 j 取 ``indices[j::N_sum]``（步长
    N_sum）；V1 中对应 ``reshape(m,N_sum,...).sum(axis=0)``；
  - ``Ctype='B'``：连续块分组，按 ``numpy.array_split(indices,N_sum)``
    均分（V1 对应 ``reshape(N_sum,m,...).sum(axis=1)``）；
    ``N_sum`` 不能整除 ``Nev`` 时 V1 报错，V2/V3/V4 对 ``B`` 用
    array_split 可产生不等长块。
* **压缩方案 V1–V4**：
  - **V1 求和压缩**：每组 m 个正交向量求和后除以 ``√m``；组内正交
    保证输出仍正交归一（范数平方 = m·(1/m)=1）。要求 ``Nev % N_sum
    == 0``；输出 ``(N_sum, ...)``。
  - **V2 随机抽取压缩**：把 Nev 向量按 ``n_groups = N_sum //
    N_extract`` 组划分，每组无放回随机抽 ``N_extract`` 个本征模原样
    输出（非组合）；输出长度 ``n_groups*N_extract = N_sum``；要求
    ``N_sum % N_extract == 0`` 且每组至少 N_extract 个向量；实现用
    ``np.sort(rng.choice(len(grp), size=N_extract, replace=False))``
    保持组内索引升序，再拼接。
  - **V3 随机正交投影压缩**：每组用 ``N_extract`` 个随机**正交归一**
    行向量对组内向量做线性组合（``rows @ block``），在输入组内正交
    归一前提下输出仍正交归一；默认 ``check=True`` 后验计算 Gram 并
    在偏差超过 ``max(1e-8, 16·eps_real)`` 时抛 ``RuntimeError``。
  - **V4 可切换噪声策略版**：同 V3，但随机行由 ``random_type`` 决定：
    ``'orthnormal'`` 为生产路径；``'Z_2'…'Z_8'`` 是 legacy 相位表
    诊断路径（取前 n_root 个复数相位值逐元素采样，不归一也不正交化，
    输出一般不正交，不能作物理压缩结果）；字面量 ``'Z_N'`` 不是合法
    策略会被显式拒绝。``check=None`` 时仅 orthnormal 自动校验。
* **Ω 加速张量**：用于蒸馏重子收缩的方差压缩权重（``create_omega_
  accelerate``）。把 Nev 个向量分为 ``[exact] + 压缩子块 + noise`` 各
  分区；对输出张量每个多维位置（每条轴从某分区选一个向量），权重为
  各分区“无放回抽取因子” ``(空间_i − j)/(总数_i − j)`` 的乘积，并
  对同一分区出现在多个轴的对角重叠做额外修正；``conserved=True``
  时退化为常权 ``空间_i/总数_i``（dim 强制 2、跳过对角修正）；
  ``normal=True`` 且 dim=2 时用 DΩD 对称缩放（迭代）使每行和 = Nev。
* **BI（Blending）异常向量筛选**：默认 5 组、每大组 20 向量、每 10
  向量子块剔除子块**首向量**。C24P29（``exact=50``）→ 异常索引
  ``[50,60,70,80,90,100,110,120,130,140]``；F32P30（``exact=100``）→
  ``[100,110,…,190]``。``bi_kept_indices`` 返回剔除后的原编号保留索引
  （如 650/50→640 个、400/100→390 个、源汇轴 150/50→140 个）；
  ``filter_bi_modes`` 按 kind（vector/peram/gen）在对应模式轴上按该
  规则 ``take`` 保留向量（不修改输入）。

随机性与可复现性
----------------
* 随机性统一由 ``numpy.random.default_rng(seed)``（绝对种子或已有
  Generator）生成 numpy 随机数，再 ``backend.asarray(..., dtype=vecs.dtype)``
  送入活动后端；不依赖全局后端 RNG，因此相同 seed + numpy 版本下
  跨后端可复现。
* 输出 dtype 跟随输入（保留 complex64 显存收益，不再硬编码 complex128）；
  ``_to_numpy_dtype`` 只用于构造 host 输出容器。
* V2 用 ``rng.choice(..., replace=False)`` 替代原版 while 去重循环；
  legacy Z_n 用向量化查表采样。

公开 API 一览
-------------
=========================================  ==============================
名称                                        职责
=========================================  ==============================
``inner_product(init,test,mode='')``        交叉 Gram；''→C, 'abs'→|C|²
``check_orthonormal(eigvecs,tol,check_normal,verbose)``
                                            正交归一检查（NaN 返回 False）
``normalize(vectors)``                      逐向量归一化（保持形状）
``orthnormal_append(vectors_init,vector)``  Gram–Schmidt 追加单向量
``create_noise(vectors_init,n_extra,dtype,seed)``
                                            正交补随机噪声向量追加
``compress_matrix_V1(vecs,N_sum,Ctype)``    组内求和÷√组大小
``compress_matrix_V2(vecs,N_sum,N_extract,Ctype,seed)``
                                            组内无放回随机抽取
``compress_matrix_V3(vecs,N_sum,N_extract,Ctype,seed,check)``
                                            随机正交投影压缩
``compress_matrix_V4(...,random_type,check)``
                                            V3 + 可切换噪声策略
``create_omega_accelerate(n_voxel,...)``     Ω 加速权重张量（dim=2/3）
``bi_anomaly_indices(exact,n_groups,block_size,subblock_size)``
                                            BI 异常子块首向量索引
``bi_kept_indices(n_total,exact,...)``      BI 剔除后的保留原索引
``filter_bi_modes(data,kind,exact,...)``    按 BI 规则剔除模式轴向量
=========================================  ==============================

内部辅助/常量
-------------
``_as_rng``、``_flatten_vol``、``_split_indices``、``_ZN_VALUES``/
``_LEGACY_ZN_ROOTS``（legacy 相位表与 Z_2..Z_8 映射）、``_random_rows``、
``_compress_projection``（V3/V4 共享内核）、``_to_numpy_dtype``。

与 lqcddb 原版的差异（工程化重构，物理语义不变）
------------------------------------------------
* ``raise print(...)`` 反模式改为 ``ValueError``；check 尾部的字符串
  比较死代码修复为真实断言；
* 随机性统一 numpy Generator（seed 可复现、跨后端一致），不依赖全局
  backend.random；V2 的去重循环等价改写；legacy Z_n 向量化采样；
* 输出 dtype 跟随输入；Ω 张量新增参数校验/对称性/收敛性显式报错
  （原版部分分支会崩溃/静默），并支持 ``N_eigen/N_sum/N_extract``
  列表展开新参数 ``N_sum=[18]*5, N_extract=[9]*5`` 等（契约锁定形状/
  权重）。

上下游与调用方
--------------
* 上游：``pyqcd.tools._backend``（numpy/cupy/torch 适配）。
* 下游：``pyqcd.vertex.__init__`` 导出全部公开函数；``pyqcd.pipeline``
  的压缩/vertex 步骤、``pyqcd.contraction``（使用压缩后本征矢/Ω）、
  ``pyqcd.testing`` 的 blending/压缩契约（
  ``_bare_fit_and_blending_contract.py`` 等）直接调用并验证逐位/
  形状契约。不 import ``refer``/``testing``。
* 数据流：本征矢张量（后端数组）→ 归一化/压缩/随机噪声/Ω 权重 → 同/
  降维后端数组；不写盘。

最小使用示例（仅作文档说明）
============================
.. code-block:: python

    from pyqcd.vertex import (
        compress_matrix_V1, compress_matrix_V2, create_omega_accelerate,
        bi_anomaly_indices, filter_bi_modes,
    )
    small = compress_matrix_V1(eigvecs, N_sum=50, Ctype="I")
    sampled = compress_matrix_V2(eigvecs, N_sum=400, N_extract=9,
                                 Ctype="I", seed=2026)
    omega = create_omega_accelerate(
        24**3 * 3, exact=50, N_eigen=[18]*5, N_sum=[9]*5,
        N_extract=[9]*5, noise=..., dim=2)
    bad = bi_anomaly_indices(exact=50)          # [50,60,...,140]
    kept = bi_kept_indices(n_total=650, exact=50)
    vecs_kept = filter_bi_modes(vecs, kind="vector", exact=50)

注意事项/边界
--------------
1. 形状/维度约束：功能假设本征矢至少 2 维（``(N, V, ...)``）；N=0 的
   输入在归一化/内积处可能产生空数组或除零。V1 要求 ``Nev % N_sum
   == 0``；V2–V4 要求 ``N_sum % N_extract == 0`` 且每个分组非空；
   不满足抛 ``ValueError``，越界/退化（如随机正交行数超过组向量数）
   可能产生 NaN/警告，check=True 时会由后验 Gram 检查转成
   ``RuntimeError``。
2. ``check_orthonormal`` 对单向量输入（2×2 以下的 off-diagonal 空
   矩阵）调用 ``np.abs(off).max()`` 会触发 NumPy 空序列错误（实现
   边界，未特判）；含 NaN 时提前返回 False 并可选打印。
3. 随机压缩/噪声的“跨后端一致”指相同 numpy 随机数序列、相同运算
   顺序；若后端浮点累加差异（如 GPU GPU 归约顺序）可能引入微小数值
   差别，seed 可复现性在同一后端内严格。
4. ``_compress_projection``/V3/V4 把中间投影结果经 host NumPy 容器
   ``out`` 收集再 ``cp.asarray`` 回活动后端（dtype 取自输入）；大面积
   使用时含 host 中间拷贝开销；torch 张量若涉及设备/梯度可能受
   ``np.asarray`` 限制（见 ``_to_numpy_dtype`` 注释）。
5. Ω 张量：``conserved=True`` 强制 dim=2 且跳过对角修正；``normal``
   仅在 dim=2 生效（dim=3 时被静默忽略）；``ev_space`` 与 ``ev_sum``
   的分区列表来自 ``[exact]+块+[residual]/[noise]``，两者都过滤 0 项，
   调用方通常应使 residual_space 与 noise 同时为 0 或同时非 0（典型
   noise=residual_space）；若 ``residual_space=0`` 而 ``noise>0`` 会因
   分区数不一致触发 IndexError，若 residual>0/noise=0 则 residual
   不进入权重/输出（被忽略）。Ω 输出为 complex（实数权重转复数），
   形状 ``(Nev,)*dim``，Nev = sum(ev_sum)。
6. BI 筛选：``bi_anomaly_indices`` 要求 exact≥0、其余参数为正整数、
   ``block_size % subblock_size == 0``；``bi_kept_indices`` 对
   ``n_total/exact`` 只做 int 转换与 ``n_total>0, exact>=0`` 校验，并
   要求 ``n_total >= exact + n_groups*block_size``；``filter_bi_modes``
   依赖数组 ``.take(indices, axis=...)`` 接口（numpy/cupy 数组），返回
   新数组不改输入。``exact=0`` 会跳过整个 BI 区校验条件并对所有组
   剔除子块首项（仍要求 block_size 可整除）。
"""
from __future__ import annotations

import numpy as np

from ..tools._backend import get_backend


def _as_rng(seed=None):
    """把 ``seed`` 统一成 numpy ``Generator``（None 使用新熵源）。

    若 ``seed`` 已是 ``np.random.Generator`` 原样返回（便于复用流的
    随机序列）；否则 ``np.random.default_rng(seed)``（支持 int/None/
    SeedSequence 等 numpy 合法种子）。不消耗全局 ``np.random`` 状态。
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _flatten_vol(vectors):
    """把 ``(N, ...)`` 特征向量数组展平为 ``(N, V)``，并返回原 shape。

    ``shape = tuple(vectors.shape)``；``reshape(shape[0], -1)`` -> 每个
    向量占一行（V = 其余维乘积 = Nz*Ny*Nx*Nc）。要求输入至少有 1 维；
    若输入是一维 ``(N,)``，得到 ``(N,1)``、原 shape ``(N,)``。
    """
    shape = tuple(vectors.shape)
    return vectors.reshape(shape[0], -1), shape


def inner_product(init_vector, test_vector, mode=''):
    """计算两组向量的交叉 Gram 矩阵 ``C_ij = Σ_v init_i(v)* · test_j(v)``。

    两输入都经 ``_flatten_vol`` 转成 ``(N_init,V)``/``(N_test,V)``，
    要求体积 V 相同（否则 ``ValueError("体积不一致: ...")``）；用
    ``einsum('iv,jv->ij', a.conj(), b)`` 一次得到复内积矩阵
    ``(N_init, N_test)``。

    Parameters
    ----------
    init_vector : array-like, shape (N_init, ...)
        第一组向量（第 0 轴为向量数；其余维展平）。
    test_vector : array-like, shape (N_test, ...)
        第二组向量，体积必须与 init 相同。
    mode : {'' , 'abs'}, default ``''``
        ``''`` 返回复 Gram 矩阵 C；``'abs'`` 返回逐元素 ``c*conj(c)``
        （即 |C_ij|²，复数 dtype 虚部为 0）。其他值抛 ``ValueError``。

    Returns
    -------
    backend array, shape (N_init, N_test)
        复内积矩阵（或模平方，当 ``mode='abs'``）；保留输入后端。

    Raises
    ------
    ValueError
        两组向量体积不一致，或 ``mode`` 未知。
    """
    cp = get_backend()
    a, _ = _flatten_vol(cp.asarray(init_vector))
    b, _ = _flatten_vol(cp.asarray(test_vector))
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"体积不一致: {a.shape[1]} vs {b.shape[1]}")
    # <a_i, b_j> = Σ_v a_i(v)* b_j(v)
    c = cp.einsum('iv,jv->ij', a.conj(), b)
    if mode == '':
        return c
    if mode == 'abs':
        # |c|² = c * conj(c)（逐元素模平方，保留复数容器/虚部 0）。
        return c * cp.conj(c)
    raise ValueError(f"未知 mode: {mode}")


def check_orthonormal(eigvecs, tol=1e-10, check_normal=True, verbose=False):
    """检查特征向量组是否正交（并可选归一）：Gram 矩阵对角≈1、非对角 < tol。

    实现：先 ``cp.asarray``；若任一元素 NaN，verbose 时打印
    ``"eigen have nan"`` 并立即返回 False。否则展平并计算
    ``gram = V V†``（``einsum('nv,mv->nm', flat, flat.conj())``），
    搬到 host numpy。令 ``off = gram − diag(diag(gram))``（去对角）：
    * ``check_normal=True``：若 ``max|diag(gram)−1| >= tol`` 则 ok=False
      （verbose 打印坏向量数与最大误差）；
    * 若 ``max|off| >= tol`` 则 ok=False（verbose 打印超阈值的无序对
      数 ``len(argwhere)``）；
    * 否则若 verbose 且 ok 打印 ``"orthonormal within tol=..."``。
    返回 bool。

    Parameters
    ----------
    eigvecs : array-like, shape (N, ...)
        待检查特征向量组（后端数组/可转换对象）。
    tol : float, default 1e-10
        绝对容差；对角归一误差与非对角正交误差都以它为门槛。
    check_normal : bool, default True
        是否检查对角元接近 1；False 只检查非对角。
    verbose : bool, default False
        打印失败统计/成功提示。

    Returns
    -------
    bool
        是否满足（相应检查项）；含 NaN 立即 False。

    Notes
    -----
    * Gram 使用 ``V V†``（不对第一个向量共轭）与 ``inner_product`` 的
      ``V†V`` 共轭方向相反；对对角/非对角模长判定等价。
    * 若只有 1 个向量，``off`` 为空矩阵，``np.abs(off).max()`` 在
      numpy 上会抛 ValueError（该边界未特判）；调用方应至少给 2 个
      向量或 check_normal=False 时同样会遇空矩阵。
    * 对 float 输入同样可运行（conj 无效但 einsum 仍算），但不做 dtype
      校验。
    """
    cp = get_backend()
    vecs = cp.asarray(eigvecs)
    if bool(cp.isnan(vecs).any()):
        # NaN 直接判失败，避免后续 Gram 比较产生无意义结果。
        if verbose:
            print("eigen have nan")
        return False
    flat, _ = _flatten_vol(vecs)
    gram = cp.einsum('nv,mv->nm', flat, flat.conj())
    gram = gram.get() if hasattr(gram, 'get') else np.asarray(gram)
    ok = True
    # 去掉对角后的矩阵，用于非对角正交性检查。
    off = gram - np.diag(np.diag(gram))
    if check_normal:
        diag_err = np.abs(np.diag(gram) - 1.0).max()
        if diag_err >= tol:
            if verbose:
                bad = int((np.abs(np.diag(gram) - 1.0) >= tol).sum())
                print(f"eigen don't normal ({bad} vectors, max err {diag_err:.2g})")
            ok = False
    if np.abs(off).max() >= tol:
        if verbose:
            pos = np.argwhere(np.abs(off) >= tol)
            print(f"don't orth ({len(pos)} pairs)")
        ok = False
    elif verbose and ok:
        print(f"orthonormal within tol={tol}")
    return ok


def normalize(vectors):
    """逐向量归一化（保持形状、dtype 与活动后端）。

    展平为 ``(N,V)``，计算每个向量的欧氏模
    ``norm_n = sqrt(Re Σ_v vec_n(v)* vec_n(v))``，用
    ``flat / norm[:,None]`` 归一后恢复原 shape。零模向量会产生
    ``0/0 → nan/inf``（不设阈值保护；调用方需保证非零或先处理）。

    Parameters
    ----------
    vectors : array-like, shape (N, ...)
        待归一化向量组。

    Returns
    -------
    backend array
        与输入同形状的归一化向量；dtype 跟随输入（除法可能按后端规则
        提升，通常保持复数精度）。
    """
    cp = get_backend()
    flat, shape = _flatten_vol(cp.asarray(vectors))
    # 范数取内积实部开方（确保实数，即使输入为复数）。
    norm = cp.sqrt(cp.einsum('nv,nv->n', flat.conj(), flat).real)
    return (flat / norm[:, None]).reshape(shape)


def orthnormal_append(vectors_init, vector):
    """按 Gram–Schmidt 追加单个向量到规范正交集（先投影去分量再归一）。

    先把 ``vectors_init`` 归一化（``normalize``），并把新 ``vector``
    展平/归一；计算新向量在原正交基上的系数
    ``coeff[m,n] = Σ_v base[n,v]* · new[m,v]``（m=1），从 new 中减去
    ``Σ_n coeff[m,n] base[n,v]``，再归一化并沿第 0 轴 ``append``。
    返回形状为 ``(N_init+1, ...)``（其余维取原 init 的形状）。

    Parameters
    ----------
    vectors_init : array-like, shape (N, ...)
        已有向量组（会被归一化，不要求原始已归一，但应线性无关；
        若不正交，投影仅按原基做一次，严格 Gram–Schmidt 依赖基已正交）。
    vector : array-like, shape (...,) or (1, ...)
        待追加单向量；总长度必须与 init 每行体积相同（否则减法广播
        错误）。

    Returns
    -------
    backend array, shape (N+1, ...)
        追加并重新归一后的向量组；原数组不被修改。
    """
    cp = get_backend()
    init = cp.asarray(vectors_init)
    base, shape = _flatten_vol(normalize(init))
    new = cp.asarray(vector).reshape(1, -1)
    new = normalize(new)
    # coeff[m,n] = <base_n, new_m>（m 仅 0 行）；用于从 new 扣除投影。
    coeff = cp.einsum('nv,mv->mn', base.conj(), new)
    new = normalize(new - cp.einsum('mn,nv->mv', coeff, base))
    out = cp.append(base, new, axis=0)
    return out.reshape((shape[0] + 1,) + shape[1:])


def create_noise(vectors_init, n_extra, dtype='complex', seed=None):
    """在 ``vectors_init`` 张成空间的正交补生成 ``n_extra`` 个归一化随机向量。

    与原版一致：均匀随机 → 投影去除既有集合分量 → 归一化 → 追加（逐个，
    后续噪声亦与前序噪声正交）。``dtype='complex'`` 时实部/虚部各均匀
    取 [-1,1]；其他值（如 ``'float'``）仅用实随机。所有随机数由
    ``_as_rng(seed)`` 的 numpy Generator 生成后
    ``cp.asarray(..., dtype=cur.dtype)`` 送入活动后端，因此同 seed 可
    复现。

    Parameters
    ----------
    vectors_init : array-like, shape (N, ...)
        已有向量组（内部先逐向量归一化）。
    n_extra : int
        追加的噪声向量数（会 ``int(n_extra)``；负值使循环不执行）。
    dtype : str, default ``'complex'``
        等于 ``'complex'`` 时生成复数均匀随机（实部/虚部分别
        ``uniform[-1,1]``）；否则仅生成实数均匀随机（随后 cast 到
        ``cur.dtype``）。
    seed : int/Generator/None, default None
        随机种子/生成器；None 用新熵源。

    Returns
    -------
    backend array, shape (N+n_extra, ...)
        归一化后的原向量 + 逐个正交化噪声向量；与输入同后端/dtype
        （噪声先转 cur.dtype）。
    """
    cp = get_backend()
    rng = _as_rng(seed)
    cur, shape = _flatten_vol(normalize(cp.asarray(vectors_init)))
    v_total = cur.shape[1]

    def rand_unit(n):
        """生成 n 个随机方向并归一（complex 用实/虚两路均匀分布）。"""
        z = rng.uniform(-1.0, 1.0, (n, v_total))
        if dtype == 'complex':
            z = z + 1j * rng.uniform(-1.0, 1.0, (n, v_total))
        t = cp.asarray(z, dtype=cur.dtype)
        return normalize(t)

    for _ in range(int(n_extra)):
        cand = rand_unit(1)
        # 投影到当前 span 的正交补：cand ← cand − Σ_n <cur_n,cand> cur_n
        coeff = cp.einsum('nv,mv->mn', cur.conj(), cand)
        cand = normalize(cand - cp.einsum('mn,nv->mv', coeff, cur))
        cur = cp.append(cur, cand, axis=0)
    return cur.reshape((cur.shape[0],) + shape[1:])


# ═══════════════════════════════════════════════════════════════════
# 分组工具：Ctype='I' 交错流 / 'B' 连续块 → 每组一个索引数组
# ═══════════════════════════════════════════════════════════════════

def _split_indices(n_ev, N_sum, Ctype):
    """把 ``0..n_ev−1`` 按 ``Ctype`` 分成 ``N_sum`` 组索引数组。

    * ``'I'``（交错流）：第 j 组为 ``idx[j::N_sum]``，组数恒为 N_sum
      （即使 N_sum>n_ev，部分组为空）；
    * ``'B'``（连续块）：``np.array_split(idx, N_sum)``，尽量均分，
      组数 N_sum（当 N_sum>n_ev 时部分为空；N_sum==0 时 array_split
      抛 ValueError）。

    Returns
    -------
    list[np.ndarray]
        长度 N_sum 的索引数组列表（host numpy，dtype 整型）。
    Raises
    ------
    ValueError
        ``Ctype`` 既非 ``'I'`` 也非 ``'B'``（或 ``'B'`` 且 N_sum=0）。
    """
    idx = np.arange(n_ev)
    if Ctype == 'I':
        return [idx[j::N_sum] for j in range(N_sum)]
    if Ctype == 'B':
        return list(np.array_split(idx, N_sum))
    raise ValueError("Ctype 须为 'I'（交错）或 'B'（块）")


def compress_matrix_V1(eigenvectors, N_sum, Ctype='I'):
    """求和压缩：每组向量求和后除以 ``√组大小``（组内正交 ⇒ 输出仍正交归一）。

    Args:
        eigenvectors: (Nev, Nz, Ny, Nx, Nc)。
        N_sum: 输出向量数（Nev 须能被 N_sum 整除）。
        Ctype: 'I' 交错 / 'B' 连续块。
    Note:
        快速路径：reshape + 单次 sum（交错=reshape(m,N_sum,…).sum(0)，
        块=reshape(N_sum,m,…).sum(1)），与逐组索引求和数值等价。

    Parameters
    ----------
    eigenvectors : array-like, shape (Nev, ...)
        输入特征向量（第 0 轴为 Nev；其余维原样保留）。
    N_sum : int
        输出向量数；必须整除 Nev（否则 ValueError），每组大小
        ``m = Nev // N_sum``。
    Ctype : {'I','B'}, default ``'I'``
        分组方式：``'I'`` 交错（组内索引步长 N_sum）、``'B'`` 连续块。

    Returns
    -------
    backend array, shape (N_sum, ...)
        组内和除以 ``sqrt(float(m))``；dtype 跟随输入/后端（sqrt 在
        后端上计算，可能按后端精度提升）。若输入向量组正交归一，输出
        仍正交归一（每组内向量线性组合的范数由除以√m 保持，组间
        因不重叠而正交）。

    Raises
    ------
    ValueError
        ``Nev % N_sum != 0`` 或 ``Ctype`` 非法（或 ``N_sum=0`` 导致
        取模 ZeroDivisionError，属未校验边界）。
    """
    cp = get_backend()
    vecs = cp.asarray(eigenvectors)
    n_ev = vecs.shape[0]
    if n_ev % N_sum:
        raise ValueError(f"Nev={n_ev} 不能被 N_sum={N_sum} 整除")
    m = n_ev // N_sum
    tail = tuple(vecs.shape[1:])
    if Ctype == 'I':
        # (m, N_sum, ...) 的第 0 轴求和 = 组 j 的索引 j::N_sum 求和。
        summed = cp.sum(vecs.reshape((m, N_sum) + tail), axis=0)
    elif Ctype == 'B':
        # (N_sum, m, ...) 的第 1 轴求和 = 连续 m 个一组求和。
        summed = cp.sum(vecs.reshape((N_sum, m) + tail), axis=1)
    else:
        raise ValueError("Ctype 须为 'I'（交错）或 'B'（块）")
    return summed / cp.sqrt(float(m))


def compress_matrix_V2(eigenvectors, N_sum, N_extract, Ctype='I', seed=None):
    """随机抽取压缩：每大组从对应本征模组无放回抽 N_extract 个。

    大组数 = ``N_sum // N_extract``（每大组产出 ``N_extract`` 个输出，
    输出为本征模**原样成员**——非组合）。实现先用 ``_split_indices
    (Nev, n_groups, Ctype)`` 分组，再每组用 numpy Generator
    ``rng.choice(len(grp), size=N_extract, replace=False)`` 无放回抽取并
    ``np.sort`` 保持组内原始次序，最后按组顺序拼接索引选回向量。

    Parameters
    ----------
    eigenvectors : array-like, shape (Nev, ...)
        输入特征向量。
    N_sum : int
        输出向量总数（须被 N_extract 整除；否则抛
        ``ValueError("N_sum 必须能被 N_extract 整除")``）。
    N_extract : int
        每大组抽出/产出的向量数（正整数；> 组大小时 ``rng.choice``
        抛 ValueError）。
    Ctype : {'I','B'}, default ``'I'``
        分组方式（同 V1；``'B'`` 用 array_split 均分，组长可有 ±1）。
    seed : int/Generator/None, default None
        随机种子/生成器（经 ``_as_rng``）；同 seed 同输入可复现。

    Returns
    -------
    backend array, shape (N_sum, ...)
        被选中的原始本征模（dtype/后端同输入）；顺序为“按组顺序、
        组内索引升序”。输出仍正交归一只当原始全体正交（抽取子集）；
        不做归一化或相位调整。
    """
    cp = get_backend()
    vecs = cp.asarray(eigenvectors)
    n_ev = vecs.shape[0]
    n_groups = N_sum // N_extract
    if n_groups * N_extract != N_sum:
        raise ValueError("N_sum 必须能被 N_extract 整除")
    rng = _as_rng(seed)
    picks = []
    for grp in _split_indices(n_ev, n_groups, Ctype):
        # 在组内无放回抽 N_extract 个下标（升序保持确定性顺序）。
        take = np.sort(rng.choice(len(grp), size=N_extract, replace=False))
        picks.append(grp[take])
    sel = np.concatenate(picks)
    # list(sel) 兼容 numpy/torch 等后端的高级索引要求。
    return vecs[list(sel)]


_ZN_VALUES = np.array([1.0 + 0j, -1.0 + 0j, 1j, -1j,
                       np.sqrt(2) + 1j * np.sqrt(2),
                       np.sqrt(2) - 1j * np.sqrt(2),
                       -np.sqrt(2) + 1j * np.sqrt(2),
                       -np.sqrt(2) - 1j * np.sqrt(2)], dtype=complex)
# legacy 相位表 Z_n（n=2..8）取 _ZN_VALUES 的前 n 个值逐元素均匀采样；
# 注意这些集合不归一（√2±i√2 的模为 2），仅作参考实现的诊断路径。
_LEGACY_ZN_ROOTS = {
    f'Z_{n_root}': n_root for n_root in range(2, len(_ZN_VALUES) + 1)
}


def _random_rows(v_dim, k, scheme, rng):
    """生成 ``k × v_dim`` 随机行矩阵（正交随机基或 legacy 相位表采样）。

    * ``scheme == 'orthnormal'``：逐行生成复均匀随机向量
      （实/虚部 ``uniform[-1,1]``）并归一；第一行直接归一，后续行用
      Gram–Schmidt 去除在已有行上的投影后归一（系数为
      ``rows.conj() @ z``），返回 ``k×v_dim`` 的 **numpy complex128**
      行矩阵。要求 ``k <= v_dim``（超过时线性相关归一化产生 nan/除零）。
    * ``scheme in {'Z_2',...,'Z_8'}``：按 ``_LEGACY_ZN_ROOTS`` 取
      ``n_root``，用
      ``_ZN_VALUES[rng.integers(0, n_root, (k, v_dim))]`` 逐元素独立
      采样；**不做行归一/正交化**（数值模长 1 或 2），仅诊断用。
    * ``'Z_N'`` 等其他字符串/非字符串：抛 ``ValueError``（消息列出合法
      方案并说明字面量 Z_N 无效）。

    返回 numpy 数组（调用方再转后端 dtype）；随机消耗顺序由 rng 状态
    决定，同 seed 可复现。
    """
    if scheme == 'orthnormal':
        def rand_unit_row():
            """生成一个 (v_dim,) 归一化复随机行向量（numpy）。"""
            z = rng.uniform(-1, 1, (1, v_dim)) \
                + 1j * rng.uniform(-1, 1, (1, v_dim))
            return (z / np.linalg.norm(z)).reshape(-1)

        rows = rand_unit_row()[None, :]
        for _ in range(k - 1):
            z = rand_unit_row()
            # 正交化：去除沿既有行的分量（系数 = ⟨row_r, z⟩，共轭在行侧）
            # rows.conj() @ z 给出各行与 z 的内积；减去系数×行后重新归一。
            z = z - (rows.conj() @ z).ravel() @ rows
            rows = np.vstack([rows, (z / np.linalg.norm(z))[None, :]])
        return rows
    if isinstance(scheme, str) and scheme in _LEGACY_ZN_ROOTS:
        n_root = _LEGACY_ZN_ROOTS[scheme]
        # 在 0..n_root-1 中逐元素均匀取相位表下标（向量化等价采样）。
        return _ZN_VALUES[rng.integers(0, n_root, (k, v_dim))]
    raise ValueError(
        f"未知噪声方案: {scheme!r}; random_type 仅接受 'orthnormal' 或 "
        "legacy diagnostic 'Z_2'..'Z_8'（字面量 'Z_N' 无效）")


def compress_matrix_V3(eigenvectors, N_sum, N_extract, Ctype='I', seed=None,
                       check=True):
    """随机正交投影压缩：每大组用 N_extract 个正交随机基投影。

    输出正交性由随机基正交性 × 输入组内正交性保证（check=True 时校验）。
    等价于调用 ``_compress_projection(..., scheme='orthnormal',
    seed=seed, check=check)``。

    Parameters
    ----------
    eigenvectors : array-like, shape (Nev, ...)
        输入特征向量（应为正交归一，至少组内正交；否则输出不正交，
        check=True 会抛 RuntimeError）。
    N_sum : int
        输出向量总数；必须能被 N_extract 整除
        （``n_groups = N_sum // N_extract`` 个大组）。
    N_extract : int
        每大组输出向量数（随机正交行数）。
    Ctype : {'I','B'}, default ``'I'``
        分组方式（交错/连续块），分组数 n_groups。
    seed : int/Generator/None, default None
        随机种子/生成器（可复现）。
    check : bool, default True
        是否在返回前做正交归一后验检查；失败抛 ``RuntimeError``（阈值
        ``max(1e-8, 16·eps)``）。

    Returns
    -------
    backend array, shape (N_sum, ...)
        投影组合后的特征向量，dtype 跟随输入。实现经 host complex 容器
        收集后 ``cp.asarray`` 回活动后端。
    """
    return _compress_projection(eigenvectors, N_sum, N_extract, Ctype,
                                scheme='orthnormal', seed=seed, check=check)


def compress_matrix_V4(eigenvectors, N_sum, N_extract, Ctype='I', seed=None,
                       random_type='orthnormal', check=None):
    """V3 的噪声策略可切换版（orthnormal 生产 / legacy Z_n 诊断）。

    Args:
        random_type: ``'orthnormal'`` 为生产路径；``'Z_2'``…``'Z_8'``
            是 lqcddb legacy 相位表诊断路径。legacy 行不归一，输出一般
            不正交，不能作为正交压缩结果使用；``'Z_N'`` 只是文档占位符，
            会被显式拒绝。
        check: ``None`` 时仅对 orthnormal 自动校验。legacy Z_n 传
            ``check=True`` 会执行正交归一检查并在预期不满足时抛错。

    Parameters
    ----------
    eigenvectors, N_sum, N_extract, Ctype, seed
        同 ``compress_matrix_V3``。
    random_type : str, default ``'orthnormal'``
        传给 ``_compress_projection(scheme=...)`` / ``_random_rows`` 的
        随机行策略；合法 ``'orthnormal'`` 或 ``'Z_2'..'Z_8'``，其他值
        抛 ``ValueError``。
    check : bool or None, default None
        None 时等于 ``random_type == 'orthnormal'``（legacy 默认不检查）；
        显式 True/False 覆盖，决定是否执行正交归一后验检查。

    Returns
    -------
    backend array, shape (N_sum, ...)
        同 V3；legacy 路径通常非正交归一，仍返回结果（check=False 或
        默认 None 时）。
    """
    do_check = (random_type == 'orthnormal') if check is None else check
    return _compress_projection(eigenvectors, N_sum, N_extract, Ctype,
                                scheme=random_type, seed=seed, check=do_check)


def _compress_projection(eigenvectors, N_sum, N_extract, Ctype, scheme,
                         seed, check):
    """V3/V4 共享内核：按组随机投影压缩，可选后验正交归一检查。

    流程：
    1. ``vecs = backend.asarray(eigenvectors)`` 取活动后端数组；
       ``n_ev = vecs.shape[0]``；``n_groups = N_sum // N_extract``；
       若 ``n_groups*N_extract != N_sum`` 抛 ValueError；
    2. 用 ``_as_rng(seed)`` 建 Generator；构造 host 输出容器
       ``out = np.empty((N_sum,)+vecs.shape[1:], dtype=_to_numpy_dtype(vecs))``；
    3. 对 ``_split_indices(n_ev, n_groups, Ctype)`` 的每组 ``grp``：
       取块 ``block=vecs[list(grp)]``，展平 ``v_flat``（l×V）；
       生成随机行 ``rows = _random_rows(len(grp), N_extract, scheme,
       rng)``（N_extract×l，numpy）；``proj = cp.asarray(rows,
       dtype=vecs.dtype) @ v_flat`` → (N_extract,V)，reshape 回后写入
       ``out[pos:pos+N_extract]``（``proj.get()`` 若存在，否则
       ``np.asarray(proj)``；pos 递增）；
    4. ``result = cp.asarray(out)`` 回活动后端；
    5. 若 ``check``：搬到 host，算 Gram ``g @ g.conj().T``（g 为
       (N_sum,V)），计算 ``off_err = max|gram−diag(diag(gram))|``、
       ``norm_err=max|diag(gram)−1|``，容差
       ``max(1e-8, 16*np.finfo(real_dtype).eps)``；任一超标抛
       ``RuntimeError("compress 投影失去正交归一: off=... norm=... tol=...")``。
    返回 ``result``。

    注意：
    * 随机行由 numpy 生成后转为输入后端 dtype；投影矩阵乘/写入的数值
      路径含 host 中间容器（``np.empty`` → 每块 host 赋值 → 转回后端）。
    * 组数与组大小由 ``Ctype`` 决定；``'B'`` 的 array_split 组大小可
      不齐，``_random_rows`` 每块按实际 len(grp) 生成；``N_extract >
      组大小`` 对 orthnormal 会产生零向量/NaN（check 捕获）。
    * ``out`` dtype 来自 ``_to_numpy_dtype(vecs)``：经 ``.get()`` 取
      numpy 容器 dtype，若无 ``.get()`` 则对原对象 ``np.asarray``
      取 dtype（torch 张量需可隐式转 numpy；否则此处抛错）。
    * 该函数不做分组大小整除校验（V3/V4 接口也未校验 n_ev 与 groups
      关系）；只校验 N_sum % N_extract。
    """
    cp = get_backend()
    vecs = cp.asarray(eigenvectors)
    n_ev = vecs.shape[0]
    n_groups = N_sum // N_extract
    if n_groups * N_extract != N_sum:
        raise ValueError("N_sum 必须能被 N_extract 整除")
    rng = _as_rng(seed)
    out = np.empty((N_sum,) + tuple(vecs.shape[1:]),
                   dtype=_to_numpy_dtype(vecs))
    pos = 0
    for grp in _split_indices(n_ev, n_groups, Ctype):
        block = vecs[list(grp)]
        v_flat, _ = _flatten_vol(block)
        # rows (N_extract, len(grp))：随机线性组合系数；proj=(N_extract,V)。
        rows = _random_rows(len(grp), N_extract, scheme, rng)
        proj = cp.asarray(rows, dtype=vecs.dtype) @ v_flat  # (N_extract, V)
        proj = proj.reshape(N_extract, *vecs.shape[1:])
        # 写回 host 容器（cupy 用 .get() 同步；其他后端 np.asarray）。
        out[pos:pos + N_extract] = proj.get() if hasattr(proj, 'get') \
            else np.asarray(proj)
        pos += N_extract
    result = cp.asarray(out)
    if check:
        flat = result.get() if hasattr(result, 'get') else np.asarray(result)
        g = flat.reshape(N_sum, -1)
        gram = g @ g.conj().T
        off_err = np.abs(gram - np.diag(np.diag(gram))).max()
        norm_err = np.abs(np.diag(gram) - 1.0).max()
        # 容差随实精度：float32 放宽到 ~1.9e-6（16 eps），下限 1e-8。
        real_dtype = np.empty((), dtype=g.dtype).real.dtype
        tolerance = max(1e-8, 16 * np.finfo(real_dtype).eps)
        if off_err > tolerance or norm_err > tolerance:
            raise RuntimeError(
                f"compress 投影失去正交归一: off={off_err:.2g} "
                f"norm={norm_err:.2g} tol={tolerance:.2g}")
    return result


def _to_numpy_dtype(arr):
    """后端数组 → numpy dtype（构造宿主侧输出容器用）。

    若对象有 ``.get()``（CuPy/适配对象）先取 host 数组；否则直接
    ``np.asarray(arr)``（numpy 或可隐式转换的 Torch CPU 张量）并读取
    dtype。仅返回 dtype，不保留数据视图；供 ``_compress_projection``
    预分配 ``np.empty`` 容器。
    """
    a = np.asarray(arr.get() if hasattr(arr, 'get') else arr)
    return a.dtype


# ═══════════════════════════════════════════════════════════════════
# Ω 加速张量（蒸馏重子收缩的方差压缩权重，lqcddb create_omega_accelerate）
# ═══════════════════════════════════════════════════════════════════

def create_omega_accelerate(n_voxel, exact=0, N_eigen=None, N_sum=None,
                            N_extract=None, noise=0, conserved=False,
                            normal=False, dim=2):
    """构建 Ω 加速权重张量（任意 dim=2/3 维，exact+块压缩+噪声三段分区）。

    照抄 ``refer/sush lqcddb vertex.py::create_omega_accelerate`` 的语义
    （不 import 来源）：把用于收缩的 ``Nev = Σev_sum`` 个向量按
    ``[exact] + 压缩块 + noise`` 分区，``Ω[a₁,…,a_dim]`` 给出逐分区的
    方差压缩权重 ``w_i^{(j)} = (space_i − j)/(sum_i − j)``（part i 同时
    出现在 j 个维度时的重叠修正；``conserved`` 模式退化为 ``space_i/sum_i``
    无对角修正）。exact-only 时 Ω ≡ 1（无压缩无修正）。

    Args:
        n_voxel: 单向量的体素数 V = Nz·Ny·Nx·Nc。
        exact: 精确保留的本征矢数量。
        N_eigen/N_sum/N_extract: 各块压缩前/后数量与每子块抽取数
                （给出 N_eigen 时按 N_sum/N_extract 展开为子块列表，
                与 V1/V2/V3/V4 压缩方案的输出分组一一对应）；三者须
                等长且元素为正整数，不做块压缩时三者均传 None。
        noise: 噪声向量数量。
        conserved: 守恒模式（权重恒为 space/sum，dim 强制 2）。
        normal: dim=2 时以 DΩD 对称平衡到每行和均为 Nev。
        dim: 输出张量维度（2 或 3）。
    Returns:
        复数 Ω 张量 (Nev,)*dim（Nev = exact + Σ子块输出 + noise）。

    校验与展开细节
    --------------
    * ``n_voxel`` 必须是正整数；``exact``/``noise`` 非负整数；
      ``dim`` 只允许 2/3（否则 ValueError）；``conserved=True`` 强制
      ``dim=2``。
    * ``N_eigen``/``N_sum``/``N_extract`` 经 ``_positive_integer_list``
      转 list 并校验元素为正整数（非 bool）。三者必须等长（长度均为
      0 表示不做块压缩）；否则 ValueError。
    * ``exact + ΣN_eigen ≤ n_voxel``（否则 ValueError）。
    * 块展开：若给出 ``N_eigen``，对每个块
      ``(ne, ns, nex)`` 要求 ``ns % nex == 0``（子块数
      ``ngrp = ns//nex``）、``ne % ngrp == 0``（每子块输入数
      ``per = ne//ngrp``）、``nex ≤ per``；展开为 ngrp 个输出子块，
      每个输出大小 ``nex``、输入空间 ``per``（与 ``_split_indices``
      的分组一致；对应 V2/V3/V4 每子块抽 N_extract 个）。若不给出
      ``N_eigen``（三 list 空），``tran_n_sum = N_sum``、
      ``tran_n_eigen = N_sum``（原版对齐路径；通常此时 N_sum 也应为空）。
      三者必须同时给出或同时为空（仅给部分会因等长校验被拒绝）。
    * ``residual_space = n_voxel − (exact + Σtran_n_eigen)``；
      ``noise ≤ residual_space`` 否则 ValueError。
    * 分区空间与分区总数：
      ``ev_space = [x for x in [exact]+tran_n_eigen+[residual_space] if x]``；
      ``ev_sum = [x for x in [exact]+tran_n_sum+[noise] if x]``；
      ``len_space = len(ev_sum)``；``nev = sum(ev_sum)``（至少一个分区
      非零，否则 ValueError）。
    * 权重计算：对 i（分区）与 j（该分区在张量中出现的次数索引）：
      ``conserved`` 时 ``weights[i,j]=ev_space[i]/ev_sum[i]``；非守恒
      时 ``j≥ev_sum[i]`` 取 1（避免 0/0，高阶无放回因子取中性元），
      否则 ``(ev_space[i]−j)/(ev_sum[i]−j)``。
    * 张量填充：用 ``combinations(range(dim*len_space), dim) % len_space``
      去重枚举 dim 维分区标签组合（多重集）；对每个组合 pos 计算
      ``position=[slices[p] for p in pos]`` 与
      ``w = ∏_i ∏_{j<used[i]} weights[i,j]`` 写入对应子块；随后对
      每个非 exact 分区（``extra`` 从 ``1 if exact else 0`` 起）做
      对角重叠修正（``conserved`` 跳过）：对同一分区出现在 2..used
      个轴的所有轴组合，在“这些轴坐标相等”的对角掩码上把子块值改为
      ``w / ∏ weights[extra, used−1−k]``；``exact>0`` 时分区 0 视为
      精确分区，不做该修正。
    * ``normal=True`` 且 dim=2：要求 Ω 全为有限正数且对称
      （``max|Ω−Ωᵀ| ≤ 1e-13·max(1,nev)``）；用迭代缩放
      ``scale *= sqrt(nev / (scale*(Ω@scale)))`` 平衡行和至
      ``1e-13·max(1,nev)`` 内（最多 10000 次）；不收敛/非正/非有限/
      后验误差超限均抛 ``RuntimeError``。``normal`` 对 dim=3 不生效
      （被跳过，不报错）。
    * 返回 ``cp.asarray(omega).astype(complex)``（实权重的复数表示，
      在活动后端）。

    边界
    ----
    * 过滤 0 项后 ``len(ev_space)`` 应与 ``len(ev_sum)`` 一致；若
      ``residual_space=0`` 且 ``noise>0`` 会导致
      ``weights[i,j]`` 循环访问 ``ev_space[i]`` 越界（IndexError）；
      若 ``residual_space>0`` 且 ``noise=0``，残余分区不进入 ev_sum，
      从而不出现在权重/输出中。典型用法令 residual 与 noise 同时为
      0 或同时非 0（通常 ``noise=residual_space``）。
    * 输出元素数 ``nev**dim``；dim=3 时大尺寸张量分配需注意内存。
    """
    from itertools import combinations
    cp = get_backend()

    def _is_integer(value):
        """判断 value 是否为非 bool 的 Python/NumPy 整型。"""
        return (isinstance(value, (int, np.integer))
                and not isinstance(value, (bool, np.bool_)))

    def _positive_integer_list(name, values):
        """None → []；否则转 list 并校验元素均为非 bool 正整数。"""
        if values is None:
            return []
        try:
            result = list(values)
        except TypeError as exc:
            raise ValueError(f"{name} 须为正整数列表") from exc
        if any(not _is_integer(value) or value <= 0 for value in result):
            raise ValueError(f"{name} 的元素须均为正整数")
        return result

    if not _is_integer(n_voxel) or n_voxel <= 0:
        raise ValueError("n_voxel 须为正整数")
    if not _is_integer(exact) or exact < 0:
        raise ValueError("exact 须为非负整数")
    if not _is_integer(noise) or noise < 0:
        raise ValueError("noise 须为非负整数")
    if not _is_integer(dim) or dim not in (2, 3):
        raise ValueError("dim 仅支持 2 或 3")
    if conserved:
        dim = 2
    n_eigen = _positive_integer_list("N_eigen", N_eigen)
    n_sum_in = _positive_integer_list("N_sum", N_sum)
    n_extract = _positive_integer_list("N_extract", N_extract)
    if len({len(n_eigen), len(n_sum_in), len(n_extract)}) != 1:
        raise ValueError("N_eigen/N_sum/N_extract 须为等长列表")
    if exact + sum(n_eigen) > n_voxel:
        raise ValueError("exact 与 N_eigen 总量不得超过 n_voxel")

    # 子块展开：每块按 N_sum/N_extract 切成若干 sum=N_extract 的子块。
    # 契约与原版一致：块压缩必须给全 (N_eigen, N_sum, N_extract) 三元组——
    # 原版对"仅 N_sum"输入直接越界崩溃（实跑验证），此处显式拒绝。
    tran_n_sum, tran_n_eigen = [], []
    if n_eigen:
        for block_index, (ne, ns) in enumerate(zip(n_eigen, n_sum_in)):
            nex = n_extract[block_index]
            if ns % nex:
                raise ValueError(
                    f"N_sum={ns} 不能被 N_extract={nex} 整除")
            ngrp = ns // nex
            if ne % ngrp:
                raise ValueError(
                    f"块大小 {ne} 不能均分为 {ngrp} 子块")
            per = ne // ngrp
            if nex > per:
                raise ValueError(
                    f"N_extract={nex} 超过子块可抽样空间 {per}")
            for _ in range(ngrp):
                tran_n_sum.append(nex)
                tran_n_eigen.append(per)
    else:
        tran_n_sum, tran_n_eigen = n_sum_in, n_sum_in

    residual_space = n_voxel - (exact + sum(tran_n_eigen))
    if noise > residual_space:
        raise ValueError(
            f"noise={noise} 超过剩余可抽样空间 {residual_space}")
    ev_space = [x for x in ([exact] + tran_n_eigen
                            + [residual_space])
                if x != 0]
    ev_sum = [x for x in ([exact] + tran_n_sum + [noise]) if x != 0]
    len_space = len(ev_sum)
    nev = sum(ev_sum)
    if nev == 0:
        raise ValueError("至少须选择一个 exact、压缩或 noise 向量")

    slices = [slice(sum(ev_sum[:i]), sum(ev_sum[:i + 1]))
              for i in range(len_space)]
    weights = np.empty((len_space, dim), dtype=float)
    for i in range(len_space):
        for j in range(dim):
            if conserved:
                weights[i, j] = (ev_space[i]) / (ev_sum[i])
            elif j >= ev_sum[i]:
                # n 个输出标签至多产生 n 个不同指标；j≥n 的高阶
                # 无放回因子不会对应可实现元素，取乘法中性元避免 0/0。
                weights[i, j] = 1.0
            else:
                weights[i, j] = ((ev_space[i] - j)
                                 / (ev_sum[i] - j))

    all_pos = np.unique(np.asarray(
        list(combinations(range(dim * len_space), dim)))
        % len_space, axis=0)

    omega = np.empty([nev] * dim, dtype=float)
    for pos in all_pos:
        used = [0] * len_space
        for j in pos:
            used[j] += 1
        position = [slices[p] for p in pos]
        w = 1.0
        for si in range(len_space):
            w *= float(np.prod(weights[si, :used[si]]))
        omega[tuple(position)] = w
        # 同一分区出现在多维度时的对角重叠降权（非守恒模式）
        grid = np.ogrid[[slice(0, s.stop - s.start)
                         for s in position]]
        # part 0 仅在 exact>0 时是精确分区；否则同样需要对角重叠修正。
        for extra in range(1 if exact else 0, len_space):
            for i in range(used[extra] - 1):
                dims_of_part = np.argwhere(pos == extra).reshape(-1)
                if conserved:
                    break
                for j in list(combinations(dims_of_part.tolist(), 2 + i)):
                    sub = omega[tuple(position)]
                    w_bool = np.ones(tuple(s.stop - s.start
                                           for s in position), dtype=bool)
                    w_diag = w
                    for k in range(len(j) - 1):
                        w_bool &= (grid[j[k]] == grid[j[k + 1]])
                        w_diag /= weights[extra, used[extra] - k - 1]
                    sub[w_bool] = w_diag

    if normal and dim == 2:
        if not np.isfinite(omega).all() or not np.all(omega > 0.0):
            raise RuntimeError("DΩD 对称平衡要求 Ω 为有限正权矩阵")
        symmetry_error = float(np.max(np.abs(omega - omega.T)))
        balance_tolerance = 1e-13 * max(1, nev)
        if symmetry_error > balance_tolerance:
            raise RuntimeError(
                f"DΩD 对称平衡要求 Ω 对称: max|d|={symmetry_error:.3e}")

        scale = np.ones(nev, dtype=float)
        max_iterations = 10000
        for iteration in range(1, max_iterations + 1):
            row_sums = scale * (omega @ scale)
            if (not np.isfinite(row_sums).all()
                    or not np.all(row_sums > 0.0)):
                raise RuntimeError("DΩD 对称平衡产生非有限或非正行和")
            max_row_error = float(np.max(np.abs(row_sums - nev)))
            if max_row_error <= balance_tolerance:
                break
            scale *= np.sqrt(nev / row_sums)
            if not np.isfinite(scale).all() or not np.all(scale > 0.0):
                raise RuntimeError("DΩD 对称平衡产生非有限或非正缩放")
        else:
            raise RuntimeError(
                "DΩD 对称平衡未在 "
                f"{max_iterations} 次内收敛: max_row_error="
                f"{max_row_error:.3e}")

        omega = scale[:, None] * omega * scale[None, :]
        final_row_error = float(np.max(np.abs(omega.sum(axis=1) - nev)))
        final_symmetry_error = float(np.max(np.abs(omega - omega.T)))
        if (not np.isfinite(omega).all() or not np.all(omega > 0.0)
                or final_row_error > balance_tolerance
                or final_symmetry_error > balance_tolerance):
            raise RuntimeError(
                "DΩD 对称平衡后验检查失败: "
                f"row={final_row_error:.3e}, "
                f"sym={final_symmetry_error:.3e}, iter={iteration}")
    return cp.asarray(omega).astype(complex)


# ═══════════════════════════════════════════════════════════════════
# Blending BI 异常向量筛选（blending.md §5，C24P29/F32P30）
# ═══════════════════════════════════════════════════════════════════

def bi_anomaly_indices(exact, n_groups=5, block_size=20, subblock_size=10):
    """返回 BI 区域内每个子块首向量在原始文件中的零起始索引。

    默认 5 个大组、每组 20 向量、每 10 向量子块剔除首个：C24P29
    ``exact=50`` → ``[50, 60, 70, …, 140]``（10 个位置）；F32P30
    ``exact=100`` → ``[100, 110, …, 190]``（10 个位置）。BI 区从
    ``exact`` 个精确向量之后开始：第 ``group`` 组的起始为
    ``exact + group·block_size``，组内第 ``sub`` 个子块的起始加
    ``sub·subblock_size``；取每个子块的首项即得异常索引。

    Parameters
    ----------
    exact : int
        精确（非压缩）向量个数，必须为非 bool 整数且 ≥0（0 允许）。
    n_groups : int, default 5
        BI 大组数，必须为正整数（非 bool）。
    block_size : int, default 20
        每组向量个数，必须为正整数。
    subblock_size : int, default 10
        子块大小，必须为正整数且整除 ``block_size``。

    Returns
    -------
    np.ndarray, dtype int64, shape (n_groups * block_size//subblock_size,)
        异常向量的零起始原始索引，按组、子块顺序排列。

    Raises
    ------
    ValueError
        任一参数非正整数（exact 可为 0）或 ``block_size %
        subblock_size != 0``。
    """
    for name, value in (("exact", exact), ("n_groups", n_groups),
                        ("block_size", block_size),
                        ("subblock_size", subblock_size)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value <= 0):
            if name == "exact" and isinstance(value, (int, np.integer)) \
                    and not isinstance(value, (bool, np.bool_)) and value == 0:
                # exact=0 合法：BI 区从文件开头开始。
                continue
            raise ValueError(f"{name} 必须为正整数")
    if block_size % subblock_size:
        raise ValueError("block_size 必须能被 subblock_size 整除")
    per_block = block_size // subblock_size
    excluded = []
    for group in range(n_groups):
        start = exact + group * block_size
        for sub in range(per_block):
            # 每个子块的首向量：start + sub*subblock_size。
            excluded.append(start + sub * subblock_size)
    return np.asarray(excluded, dtype=np.int64)


def bi_kept_indices(n_total, exact, n_groups=5, block_size=20,
                    subblock_size=10):
    """BI 异常向量剔除后的保留索引（有序、原始编号，host int64）。

    要求 ``n_total >= exact + n_groups*block_size``（文件/轴长度必须
    覆盖完整 BI 区），否则抛 ``ValueError``；同时 ``n_total>0``、
    ``exact>=0``（n_total/exact 先经 ``int()`` 转换再检查；n_groups/
    block_size/subblock_size 合法性由 ``bi_anomaly_indices`` 校验）。
    通过 ``np.setdiff1d(np.arange(n_total), bi_anomaly_indices(...),
    assume_unique=True)`` 返回剔除后的有序保留索引。

    典型：650/50 → 640 个；400/100 → 390 个；源汇轴 150/50 → 140 个
    （剔除数 = ``n_groups * block_size // subblock_size``）。

    Parameters
    ----------
    n_total : int
        模式轴总长度（正整数）。
    exact : int
        精确保留向量数（非负整数）。
    n_groups, block_size, subblock_size : int
        同 ``bi_anomaly_indices``（默认 5/20/10）。

    Returns
    -------
    np.ndarray, dtype int64
        保留向量的原始下标（升序）；用 ``out.take(indices, axis=...)``
        可直接抽取保留模式。

    Raises
    ------
    ValueError
        ``n_total<=0``、``exact<0``、``n_total < exact +
        n_groups*block_size``，或 BI 参数非法。
    """
    n_total = int(n_total)
    exact = int(exact)
    if n_total <= 0 or exact < 0:
        raise ValueError("n_total 必须为正、exact 必须非负")
    required = exact + int(n_groups) * int(block_size)
    if n_total < required:
        raise ValueError(
            f"n_total={n_total} 未包含完整 BI 区域（需要至少 {required}）")
    excluded = bi_anomaly_indices(
        exact, n_groups=n_groups, block_size=block_size,
        subblock_size=subblock_size)
    # 全索引集合减去异常索引，得到升序保留列表。
    return np.setdiff1d(
        np.arange(n_total, dtype=np.int64), excluded, assume_unique=True)


def filter_bi_modes(data, kind, exact, n_groups=5, block_size=20,
                    subblock_size=10):
    """按 BI 异常规则在模式轴上剔除各子块首向量后的数组副本。

    ``kind``：``'vector'``（轴 ``-5``，维度不足 5 时用轴 0）、
    ``'peram'``（轴 ``-2,-1``）、``'gen'``（轴 ``-1``）。各轴长度须
    覆盖完整 BI 区域；返回保留向量按原始顺序排列的新数组（不修改输入）。

    Parameters
    ----------
    data : array-like
        待筛选数组（通常 numpy/cupy；需提供 ``.take(indices, axis=...)``
        以走进快路径，否则对 host 数组用 ``np.take`` 回退）。
    kind : {'vector','peram','gen'}
        要筛选的模式轴布局：
        * ``'vector'``：本征矢形状 ``(Nev,Nz,Ny,Nx,Nc)`` 时轴 -5
          （第 0 轴）；维度 <5 时轴 0；
        * ``'peram'``：perambulator 的源/汇两模式轴（-2,-1）都筛选；
        * ``'gen'``：通用最后一轴（-1）。
    exact : int
        精确保留数（传给 ``bi_kept_indices``）。
    n_groups, block_size, subblock_size : int
        同 ``bi_kept_indices``（默认 5/20/10）。

    Returns
    -------
    array-like
        筛选后的新数组（与 ``data`` 同类型/后端，若 ``.take`` 返回新
        对象）；每根被筛选轴的尺寸变为
        ``size − n_groups*(block_size//subblock_size)``。原 ``data`` 不被
        修改（``take`` 产生副本）。

    Raises
    ------
    ValueError
        ``kind`` 非三种之一；``ndim < len(axes)``（如 peram 要求 ≥2 维）；
        或某轴长度不足以覆盖完整 BI 区域（来自 ``bi_kept_indices``）。
    """
    if kind == "vector":
        # 5D 特征矢的模式轴是轴 0（-5）；低维则视为轴 0。
        axes = (-5,) if np.ndim(data) >= 5 else (0,)
    elif kind == "peram":
        # peram 的源/汇模式轴通常位于最后两轴（形如 (...,4,4,Nev,Nev)）。
        axes = (-2, -1)
    elif kind == "gen":
        axes = (-1,)
    else:
        raise ValueError("kind 必须是 'vector'、'peram' 或 'gen'")
    shape = tuple(data.shape)
    ndim = len(shape)
    if ndim < len(axes):
        raise ValueError(f"{kind} 需要至少 {len(axes)} 维数组")
    out = data
    for axis in axes:
        # 负轴归一化用于读取原 shape 尺寸；每次 take 不改变轴的秩。
        axis_norm = axis % ndim
        size = shape[axis_norm]
        indices = bi_kept_indices(
            size, exact, n_groups=n_groups, block_size=block_size,
            subblock_size=subblock_size)
        if hasattr(out, "take"):
            out = out.take(indices, axis=axis_norm)
        else:  # pragma: no cover - 非 ndarray 回退
            out = np.take(np.asarray(out), indices, axis=axis_norm)
    return out
