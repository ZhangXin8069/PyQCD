"""03_bare_matrix：三方向裸矩阵元 ratio 平均 + 拟合 + 画图（`pyqcd.analysis._bare_matrix`）
=====================================================================================

一、模块定位
------------
本模块独立实现参考脚本 ``refer/huangcl/03_bare_matrix/code_bare_matrix.py`` 的
``03_bare_matrix`` 分析步：对 x/y/z 三个空间方向分别读取 2pt 切片与胶子 OPE
三点函数，构造裸矩阵元比值 ``R``，对三方向取平均后按多个时间窗口拟合
``model_ratio``，并复用 ``_ratio2pt`` 的报告与绘图函数输出 ``ratio.png`` /
``c0.png`` / ``chi2.png``。核心数值步骤（相对时间平移、重采样、真空扣除、
拟合与绘图）与 ``02_ratio`` 共享，差异只在“方向相关的动量置换 / OPE 分量
组合 / 输入目录命名”。

二、物理背景、公式与约定
------------------------
* **方向动量置换**：为了把不同方向的算符数据统一映射到同一套坐标约定，
  ``dir_momentum(Px, Py, Pz, dir)`` 返回：

  ======  =====================
  方向   动量三元组 (Px, Py, Pz)
  ======  =====================
  ``x``   (Pz, Px, Py)
  ``y``   (Py, Pz, Px)
  ``z``   (Px, Py, Pz)
  ======  =====================

* **各方向 OPE 组合**：每个方向读取三个胶子 OPE 矩阵元切片
  ``ops_mu{mu1}_nu{nu1}``、``ops_mu3_nu{mu1}``、``ops_mu3_nu{nu1}``，再由
  ``ope_combine`` 线性组合为
  ``O = -O30 - O31 + 2·O01``（``O`` 形状 ``(Nconf, tau, z)``）。
  方向到 ``(mu1, nu1)`` 的映射为：

  * ``x`` → ``(1, 2)``，子目录 ``xdir``，动量置换 ``(Pz, Px, Py)``；
  * ``y`` → ``(2, 0)``，子目录 ``ydir``，动量置换 ``(Py, Pz, Px)``；
  * ``z`` → ``(0, 1)``，子目录 ``zdir``，动量置换 ``(Px, Py, Pz)``。

* **相对时间与断连因子化**：对每个源时 ``ti ∈ [0, Nt)``，将 2pt 与 OPE 沿
  时间轴循环平移 ``-ti`` 并截取前 ``dt_max`` 项，得到相对时间数组
  ``_corr2_rel[Nconf, Nt, dt_max]`` 与 ``_ope_rel[Nconf, Nt, dt_max, Nx]``；
  构造因子化的 ``C3[conf, ti, dt, dtau, z] = OPE(dtau) · C2(dt)``，仅填充
  ``0 <= dtau <= dt < dt_max`` 的下三角块，其余保持 0。
* **重采样与真空扣除**：分别对 2pt、OPE、C3 沿样本轴重采样到 ``Nsample``，
  扣除真空项后逐点相除：
  ``R(sample, dt, dtau, z) = mean_{ti}[(C3 - C2·OPE) / (C2 + 1e-30)].real``。
  分母加 ``eps=1e-30`` 防止零除；最终取实部（比值为实数物理量）。
* **拟合模型**：沿用 ``_disconnected.model_ratio`` 与
  ``R = c0 + c1·e^{-dE·dtau} + c1·e^{-dE·(dt-dtau)}`` 的两态对称模型，
  拟合窗口与参数由 ``FitParams`` 指定（默认 ``svdcut="auto"`` / 1e-12 语义、
  prior 优先、闭式 Jacobian 可选）；拟合由 ``_ratio2pt.do_fit_and_report``
  完成并写入可辨识性元数据。
* **数组轴序/类型/单位**：
  * 输入 2pt 切片 ``(Nconf, Nt, Nt)``，complex；
  * OPE 输入 ``(Nconf, Nx, Nt)``，complex（``Nx`` 为 z 方向长度）；
  * 输出 ratio ``(Nsample, dt_max, dt_max, Nx)``，float64（real）；
  * 本模块所有量均为裸矩阵元比值/拟合参数，无额外单位换算（拟合参数与
    时间单位由数据/``FitParams`` 约定决定）。
* **数据布局**：

  ``<data_root>/<conf_name>/momsmear<Pz><dir>/<conf_id>/twopt_slice_pp_<mom>_eginphase2_Cg5g4_nopol_ss_conf<conf_id>.npy``

  ``<data_root>/<conf_short>/<xdir|ydir|zdir>/<conf_id>/ops_mu<mu>_nu<nu>_dz<Nx>_conf<conf_id>.npz["ops"]``

  其中 ``<mom> = Px<Px>Py<Py>Pz<Pz>`` 采用置换后的三元组；``dz`` 取
  ``sampa.Nx``。

三、公开 API 一览
-----------------
* ``dir_momentum(Px, Py, Pz, dir)``：方向动量置换（公开助手，三方向能量链
  等也使用）；未知方向抛 ``ValueError``。
* ``compute_ratio_dir(data_root, sampa, dir, jack, verbose=True)``：计算单个
  方向的 ratio，返回 ``(Nsample, dt_max, dt_max, Nx)`` 实数组。
* ``run_bare_matrix(data_root, out_root, sampa, fitpa_list, plotpa,
  jack=False, parts=(1, 3), verbose=True)``：全链入口；三方向平均 → 多窗口
  拟合/读取 → 画图。返回 ``{"ratio": ..., "fit_results": {...}, "saved": [...]}``。
* 私有辅助 ``_dir_spec``、``_ratio_from_raw``、``_peak_gb`` 与
  ``_bare_fit`` 等模块无直接关系（后者为独立 bare-fit 契约工具）。

四、数据流与上下游
------------------
* **上游**：输入为 ``pyqcd.operator`` 生成的胶子 OPE 文件与 2pt 切片归档，
  参数由工作流配置/测试脚本（如 ``test0_bare`` 的 makedata）构造
  ``SampleParams2pt`` / ``FitParams`` / ``PlotParamsRatio`` 后注入。
* **内部依赖**：``._disconnected.model_ratio``（模型）、``._ratio2pt`` 的
  ``ope_combine`` / ``compute_ratio``（概念复用）、``do_fit_and_report``、
  ``plot_ratio_fits``、``._fitter.FitParams``、``._plots.get_peak_memory_gb``。
* **产物布局**：

  ``<out_root>/<conf_short>/Pz<Pz>/ratio_dtmax<N>.npy``

  ``<out_root>/<conf_short>/Pz<Pz>/tsep<start>_<end>_nex<N>/0_fit_data.npz``

  ``.../1_fit_report.txt``、``.../ratio.png``、``.../c0.png``、``.../chi2.png``

* **下游**：测试脚本 verify 读取上述 npy/npz/报告/图，检查三方向平均与参数
  恢复；``pyqcd.testing`` 的 ``test0_bare`` 契约覆盖此模块。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis._bare_matrix import run_bare_matrix
    from pyqcd.analysis._fitter import FitParams
    from pyqcd.analysis._ratio2pt import (PlotParamsRatio, SampleParams2pt)

    sampa = SampleParams2pt(
        conf_short="my_ens", conf_name="my_ens", conf_ids=[1000, 1001],
        Nt=72, Nx=24, Px=0, Py=0, Pz=2, Nsample=2, dt_max=12,
    )
    fitpa = FitParams(p0={"c0": 0.5, "c1": 0.5, "dE": 0.5},
                      dt_start=6, dt_end=10, nex=1)
    result = run_bare_matrix(
        "data_root", "out_root", sampa, [fitpa], PlotParamsRatio(),
        jack=True, parts=(1, 3), verbose=True,
    )
    print(result["saved"])   # 生成的 png 列表

六、注意事项、边界与兼容约定
----------------------------
1. **方向参数**：``dir`` 只接受 ``"x"``/``"y"``/``"z"``；``_dir_spec`` 与
   ``dir_momentum`` 均对未知方向抛 ``ValueError``。``_proton_energy`` 通过
   ``from ._bare_matrix import dir_momentum`` 复用同一置换约定，修改映射会
   同时影响三方向能量链。
2. **文件命名细节**：``compute_ratio_dir`` 读取的第二个 OPE 文件名为
   ``ops_mu3_nu{mu1}_...``，第三个为 ``ops_mu3_nu{nu1}_...``；这对应
   ``mu3`` 与 ``mu1``/``nu1`` 的组合，不要误写成 ``mu3_nu3``。
3. **内存热点**：``_ratio_from_raw`` 中 ``_corr3`` 形状为
   ``(Nconf, Nt, dt_max, dt_max, Nx)``，对大 Nconf/Nt 会占用显著内存（与
   ``_ratio2pt.compute_ratio`` 的 C3 中间数组同类）；函数在返回前释放局部
   引用，进程峰值可用 ``_peak_gb`` 查看。
4. **重采样语义**：``jack`` 由调用方注入到 ``resample``；当 ``Nconf=1`` 时
   delete-one jackknife 在统计上不可辨识，本模块未额外拦截（与
   ``_ratio2pt`` 的 NaN 保护不同），通常由上游选择合适 Nconf。
5. **断点续跑**：``parts=(start, end)`` 中只有 ``parts[0]`` 被检查：
   * ``start <= 1``：重算三方向 ratio 并保存；否则加载既有
     ``ratio_dtmax<N>.npy``（不检查方向是否重算）；
   * ``start <= 2``：逐窗口执行 ``do_fit_and_report``；否则读取既有
     ``0_fit_data.npz``；
   * ``start <= 3``：调用 ``plot_ratio_fits``；否则跳过绘图。
   若目录中缺少对应中间文件，``np.load``/``open`` 抛 ``OSError``。
6. **拟合结果键名**：``result["fit_results"]`` 的键为
   ``f"tsep{dt_start}_{dt_end}_nex{nex}"``（与目录名一致），读取旧结果时
   直接 ``dict(np.load(...))``，因此旧 npz 中的元数据数组会保留为 numpy
   标量/数组；报告/图读取层另有状态兼容逻辑（见 ``_ratio2pt``）。
7. **依赖边界**：本模块只读 ``data_root``，写 ``out_root``；不 import
   ``refer/`` 或 ``pyqcd.testing``；不改变定义在 ``_ratio2pt`` /
   ``_disconnected`` 的模型常量。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from ._disconnected import model_ratio
from ._fitter import FitParams
from ._ratio2pt import (PlotParamsRatio, SampleParams2pt, compute_ratio,
                        do_fit_and_report, load_raw, plot_ratio_fits)

def dir_momentum(Px, Py, Pz, dir):
    """按方向约定置换动量分量，返回 ``(Px, Py, Pz)`` 三元组。

    Parameters
    ----------
    Px, Py, Pz : int
        原始（数据目录/格点动量约定下）的三个动量分量。
    dir : str
        方向字符串，仅支持 ``"x"``、``"y"``、``"z"``。

    Returns
    -------
    tuple[int, int, int]
        * ``dir == "x"`` → ``(Pz, Px, Py)``
        * ``dir == "y"`` → ``(Py, Pz, Px)``
        * ``dir == "z"`` → ``(Px, Py, Pz)``

    Raises
    ------
    ValueError
        当 ``dir`` 不是 ``x``/``y``/``z`` 时抛出
        ``ValueError(f"unknown dir: {dir}")``。

    Notes
    -----
    该置换与 ``_dir_spec`` 及参考 ``refer/huangcl`` 的
    ``code_bare_matrix.py`` 一致；``_proton_energy`` 方向感知逻辑也调用
    本函数生成动量标签，因此修改时需同步三方向能量链测试。
    """
    if dir == 'x':
        return Pz, Px, Py
    if dir == 'y':
        return Py, Pz, Px
    if dir == 'z':
        return Px, Py, Pz
    raise ValueError(f"unknown dir: {dir}")


def _dir_spec(sampa: SampleParams2pt, dir: str):
    """返回指定方向的数据加载规格：动量置换、OPE 组合索引与数据子目录名。

    Parameters
    ----------
    sampa : SampleParams2pt
        含 ``Px/Py/Pz``、``Nt`` 等样本/系综参数的 dataclass。
    dir : str
        方向 ``"x"`` / ``"y"`` / ``"z"``。

    Returns
    -------
    tuple[tuple[int, int, int], tuple[int, int], str]
        ``(mom, (mu1, nu1), subdir)``：
        * ``mom`` 为 ``dir_momentum(Px, Py, Pz, dir)``；
        * ``(mu1, nu1)`` 为该方向 OPE 组合的基准指标（x→(1,2)、
          y→(2,0)、z→(0,1)）；
        * ``subdir`` 为 OPE 子目录名（``xdir`` / ``ydir`` / ``zdir``）。

    Raises
    ------
    ValueError
        ``dir`` 非 x/y/z 时抛出。

    Notes
    -----
    虽然实现里调用了 ``dir_momentum``（其本身也会校验方向），分支末尾仍保留
    显式 ``raise ValueError`` 作防御。
    """
    Px, Py, Pz = sampa.Px, sampa.Py, sampa.Pz
    if dir == 'x':
        # x 方向：动量置换 (Pz,Px,Py)，OPE 基准指标 (mu1,nu1)=(1,2)，子目录 xdir
        return dir_momentum(Px, Py, Pz, 'x'), (1, 2), 'xdir'
    if dir == 'y':
        # y 方向：动量置换 (Py,Pz,Px)，OPE 基准指标 (2,0)，子目录 ydir
        return dir_momentum(Px, Py, Pz, 'y'), (2, 0), 'ydir'
    if dir == 'z':
        # z 方向：动量置换 (Px,Py,Pz)，OPE 基准指标 (0,1)，子目录 zdir
        return dir_momentum(Px, Py, Pz, 'z'), (0, 1), 'zdir'
    raise ValueError(f"unknown dir: {dir}")


def compute_ratio_dir(data_root, sampa: SampleParams2pt, dir: str,
                      jack: bool, verbose=True) -> np.ndarray:
    """计算单个空间方向的裸矩阵元比值 ratio。

    Parameters
    ----------
    data_root : str
        输入数据根目录（其下应存在 ``<conf_name>/momsmear...`` 与
        ``<conf_short>/<dir>dir/...`` 结构）。
    sampa : SampleParams2pt
        系综/样本参数：配置编号列表、时间/空间尺寸、动量、重采样数
        ``Nsample`` 与 ``dt_max``。
    dir : str
        方向 ``"x"``/``"y"``/``"z"``。
    jack : bool
        重采样类型（True 为 delete-one jackknife，False 为 bootstrap/
        原始样本语义，取决于 ``resample`` 实现）。
    verbose : bool, default True
        是否打印加载完成与 ratio 形状信息。

    Returns
    -------
    np.ndarray, shape (Nsample, dt_max, dt_max, Nx), dtype float64
        三方向之一的重采样后裸矩阵元比值（实部）。

    Raises
    ------
    ValueError
        ``dir`` 非法（由 ``_dir_spec`` 抛出）。
    FileNotFoundError / OSError
        任一 2pt 或 OPE 文件缺失时由 ``np.load`` 抛出；本函数不吞异常。

    Notes
    -----
    1. 先用 ``_dir_spec`` 取得动量置换 ``(Px,Py,Pz)``、OPE 指标
       ``(mu1,nu1)`` 与子目录 ``sub``。
    2. 预分配 ``_corr (Nconf,Nt,Nt)``、三个 OPE 数组 ``(Nconf,Nx,Nt)``，
       逐配置读取 ``twopt_slice_pp_...npy`` 与三个
       ``ops_*_dz{Nx}_conf{id}.npz["ops"]``。
    3. 调用 ``_ratio_from_raw`` 完成 OPE 线性组合、相对时间平移、C3 因子化
       构造、重采样、真空扣除与 ratio 平均。
    """
    mom, tdir, sub = _dir_spec(sampa, dir)
    Px, Py, Pz = mom
    mu1, nu1 = tdir

    mom_tag = f"Px{Px}Py{Py}Pz{Pz}"
    _corr = np.zeros((sampa.Nconf, sampa.Nt, sampa.Nt), dtype=complex)
    _ope_01 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)
    _ope_30 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)
    _ope_31 = np.zeros((sampa.Nconf, sampa.Nx, sampa.Nt), dtype=complex)
    for i, conf_id in enumerate(sampa.conf_ids):
        corr_path = os.path.join(
            data_root, sampa.conf_name, f"momsmear{sampa.Pz}{dir}",
            str(conf_id),
            f"twopt_slice_pp_{mom_tag}_eginphase2_Cg5g4_nopol_ss_conf{conf_id}.npy")
        # 逐组态读取 2pt 切片与三个 OPE 分量（文件/键缺失时异常向上传播）
        _corr[i] = np.load(corr_path)
        ope_dir = os.path.join(data_root, sampa.conf_short, sub,
                               str(conf_id))
        _ope_01[i] = np.load(os.path.join(
            ope_dir, f"ops_mu{mu1}_nu{nu1}_dz{sampa.Nx}_conf{conf_id}.npz"))["ops"]
        _ope_30[i] = np.load(os.path.join(
            ope_dir, f"ops_mu3_nu{mu1}_dz{sampa.Nx}_conf{conf_id}.npz"))["ops"]
        _ope_31[i] = np.load(os.path.join(
            ope_dir, f"ops_mu3_nu{nu1}_dz{sampa.Nx}_conf{conf_id}.npz"))["ops"]

    if verbose:
        print(f"load finish ({dir}), 2pt shape: {_corr.shape}")

    # 组合 OPE 后调用本模块的 _ratio_from_raw；相对时间构造与 02_ratio 核心一致
    # 组合 OPE 后复用 _ratio2pt 的核心相对时间/真空扣除计算
    ratio = _ratio_from_raw(_corr, _ope_01, _ope_30, _ope_31,
                            sampa, jack, verbose=verbose)
    return ratio


def _ratio_from_raw(_corr, _ope_01, _ope_30, _ope_31, sampa, jack,
                    verbose=True):
    """从单方向的原始 2pt/OPE 数组构造重采样后的裸矩阵元 ratio。

    Parameters
    ----------
    _corr : np.ndarray, shape (Nconf, Nt, Nt), complex
        2pt 切片数组（第一轴组态，后两轴时间）。
    _ope_01, _ope_30, _ope_31 : np.ndarray, shape (Nconf, Nx, Nt), complex
        三个 OPE 分量切片；按 ``O = -O30 - O31 + 2·O01`` 组合。
    sampa : SampleParams2pt
        提供 ``Nt``、``dt_max``、``Nx``、``Nsample``。
    jack : bool
        传给 ``resample`` 的重采样方式开关。
    verbose : bool, default True
        是否打印最终 ratio 形状。

    Returns
    -------
    np.ndarray, shape (Nsample, dt_max, dt_max, Nx), float64
        ``ratio = mean_ti[(C3 - C2·OPE)/(C2 + 1e-30)].real``；仅
        ``dtau <= dt`` 的块具有非零物理内容（C3 构造时只填了下三角）。

    Raises
    ------
    ValueError
        输入尺寸与 ``sampa`` 不一致时通常在 numpy 广播/reshape 阶段抛出；
        本函数没有额外显式 ValueError。

    Notes
    -----
    * ``ope_combine`` 返回 ``(Nconf, tau, z)``。
    * 相对时间平移：对每个 ``ti`` 使用 ``np.roll(..., shift=-ti, axis=1)``
      并截取 ``[:dt_max]``；``_corr2_rel`` 形状 ``(Nconf,Nt,dt_max)``，
      ``_ope_rel`` 形状 ``(Nconf,Nt,dt_max,Nx)``。
    * C3 预分配 ``(Nconf,Nt,dt_max,dt_max,Nx)``，双重循环只填
      ``0 <= _dtau <= _dt < dt_max``；其余位置为 0。
    * 重采样后 ``corr3_disc = corr3 - corr2[:,:,:,None,None] *
      ope[:,:,None,:,:]``，对时间轴 ``axis=1`` 取均值，最终取实部。
    * ``eps=1e-30`` 为除零保护；分母中的 ``corr2`` 也可能含极小值。
    """
    from ._ratio2pt import ope_combine
    from ._disconnected import resample

    _ope = ope_combine(_ope_01, _ope_30, _ope_31)   # (Nconf, tau, z)

    _corr2_rel = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max), dtype=complex)
    _ope_rel = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max, sampa.Nx),
                        dtype=complex)
    # 对每个源时 ti 做循环平移并截取前 dt_max 项，得到相对时间数组
    for ti in range(sampa.Nt):
        corr2_shift = np.roll(_corr[:, :, ti], shift=-ti, axis=1)
        _corr2_rel[:, ti, :] = corr2_shift[:, :sampa.dt_max]
        ope_shift = np.roll(_ope, shift=-ti, axis=1)
        _ope_rel[:, ti, :, :] = ope_shift[:, :sampa.dt_max, :]

    # C3 因子化构造：只填 dtau <= dt 的下三角块（其余保持 0 以节省广播）
    _corr3 = np.zeros((sampa.Nconf, sampa.Nt, sampa.dt_max,
                       sampa.dt_max, sampa.Nx), dtype=complex)
    for _dt in range(sampa.dt_max):
        for _dtau in range(_dt + 1):
            _corr3[:, :, _dt, _dtau, :] = (
                _ope_rel[:, :, _dtau, :] * _corr2_rel[:, :, _dt][:, :, None])

    corr2 = resample(_corr2_rel, jack, sampa.Nsample)
    ope = resample(_ope_rel, jack, sampa.Nsample)
    corr3 = resample(_corr3, jack, sampa.Nsample)

    # 真空扣除：减去 C2·OPE 断连乘积项（样本轴已统一为 Nsample）
    corr3_disc = corr3 - corr2[:, :, :, None, None] * ope[:, :, None, :, :]
    # 除零保护：分母 C2 近似为零（信号衰减尾部）时避免 inf/nan 污染均值
    eps = 1e-30
    # 对相对时间轴 axis=1 求平均，取实部；输出 (Nsample, dt_max, dt_max, Nx)
    ratio = np.mean(corr3_disc / (corr2[:, :, :, None, None] + eps), axis=1).real
    if verbose:
        print(f"ratio shape: {ratio.shape}")
    return ratio


def run_bare_matrix(data_root, out_root, sampa: SampleParams2pt,
                    fitpa_list, plotpa: PlotParamsRatio, jack: bool = False,
                    parts=(1, 3), verbose=True) -> dict:
    """03_bare_matrix 全链入口：三方向 ratio 平均 → 多窗口拟合 → 画图。

    Parameters
    ----------
    data_root : str
        输入数据根目录（布局见模块文档）。
    out_root : str
        输出根目录；本函数创建
        ``<out_root>/<conf_short>/Pz<Pz>/`` 及拟合/子目录。
    sampa : SampleParams2pt
        样本/系综参数；输出子目录、文件名与 ratio 形状均由它决定。
    fitpa_list : list[FitParams]
        多个拟合窗口配置；每个窗口生成独立
        ``tsep{start}_{end}_nex{nex}`` 目录与结果。
    plotpa : PlotParamsRatio
        绘图参数（z 列表、dt 列表、坐标范围与配色）。
    jack : bool, default False
        重采样/标准误是否采用 jackknife 语义。
    parts : tuple[int, int], default (1, 3)
        断点续跑阶段元组；仅读取 ``parts[0]``：``<=1`` 计算 ratio，
        ``<=2`` 拟合，``<=3`` 画图（更大值则跳过对应阶段）。
    verbose : bool, default True
        是否打印阶段进度、峰值内存与耗时。

    Returns
    -------
    dict
        * ``"ratio"``：``(Nsample, dt_max, dt_max, Nx)`` 三方向平均 ratio；
        * ``"fit_results"``：``{window_tag: fit_result_dict}``，每个窗口的
          0_fit_data.npz 内容（含参数样本、chi2 与状态元数据）；
        * ``"saved"``：本阶段新保存的图像路径列表（追加自
          ``plot_ratio_fits``）。

    Raises
    ------
    ValueError
        方向非法；或 ``parts`` 首项大于 1 时既有 ``ratio_*.npy`` 缺失由
        ``np.load`` 抛出。拟合阶段的数据形状校验由
        ``do_fit_and_report`` 负责。
    OSError
        输入文件缺失或输出目录/文件不可写。

    Notes
    -----
    * **阶段 1**：对 ``["x","y","z"]`` 依次调用 ``compute_ratio_dir`` 并把
      三个结果求和（``ratio += ...``），循环结束后 ``ratio /= 3``；保存到
      ``<ratio_dir>/ratio_dtmax{dt_max}.npy``。注意求和使用原地累加，因此
      仅对三方向均成功返回的情形有效。
    * **阶段 2**：遍历 ``fitpa_list``，每个窗口调用
      ``do_fit_and_report(ratio, _fitpa, sampa, _fit_dir, jack, verbose)``；
      ``_fit_dir = tsep{dt_start}_{dt_end}_nex{nex}``。若跳过计算则读取
      ``_fit_dir/0_fit_data.npz``。
    * **阶段 3**：调用
      ``plot_ratio_fits(ratio, fit_result, sampa, _fitpa, plotpa, _fit_dir,
      jack, verbose)`` 并把返回的路径列表追加到 ``result["saved"]``。
    * 返回的 ``fit_results`` 键为 ``window_tag``（含 ``nex``），与
      ``fit_dir_name`` 的命名约定无关；读取端需保持同一字符串构造。
    """
    ratio_dir = os.path.join(out_root, sampa.conf_short, f"Pz{sampa.Pz}")
    os.makedirs(ratio_dir, exist_ok=True)
    ratio_path = os.path.join(ratio_dir, f"ratio_dtmax{sampa.dt_max}.npy")
    result = {"saved": []}

    if parts[0] <= 1:
        time0 = time.perf_counter()
        ratio = np.zeros((sampa.Nsample, sampa.dt_max, sampa.dt_max, sampa.Nx))
        # 三方向分别计算后等权平均；每个方向使用自己的动量置换与 OPE 组合
        for _dir in ["x", "y", "z"]:
            ratio += compute_ratio_dir(data_root, sampa, _dir, jack,
                                       verbose=verbose)
        # 除以 3 得到三方向平均裸矩阵元比值
        ratio /= 3
        np.save(ratio_path, ratio)
        if verbose:
            print(f"ratio saved to {ratio_path}")
            print(f"Peak Memory: {_peak_gb():.3f} GB")
            print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
    else:
        ratio = np.load(ratio_path)
        if verbose:
            print("===== skip compute ratio, loading ratio from file =====")
            print(f"ratio loaded, shape: {ratio.shape}")
    result["ratio"] = ratio

    # 对 fitpa_list 中每个时间窗口独立拟合并保存/读取结果
    for _fitpa in fitpa_list:
        _fit_dir = os.path.join(ratio_dir,
                                f"tsep{_fitpa.dt_start}_{_fitpa.dt_end}"
                                f"_nex{_fitpa.nex}")
        os.makedirs(_fit_dir, exist_ok=True)
        if parts[0] <= 2:
            time0 = time.perf_counter()
            fit_result = do_fit_and_report(ratio, _fitpa, sampa, _fit_dir,
                                           jack, verbose=verbose)
            if verbose:
                print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
        else:
            fit_result = dict(np.load(os.path.join(_fit_dir, "0_fit_data.npz")))
        result.setdefault("fit_results", {})[f"tsep{_fitpa.dt_start}_{_fitpa.dt_end}_nex{_fitpa.nex}"] = fit_result

        # 阶段 3：只在 parts[0]<=3 时重新画图，否则跳过以复用已有产物
        if parts[0] <= 3:
            result["saved"] += plot_ratio_fits(
                ratio, fit_result, sampa, _fitpa, plotpa, _fit_dir, jack,
                verbose=verbose)
    return result


def _peak_gb():
    """延迟导入 ``_plots.get_peak_memory_gb`` 并返回当前进程峰值内存数值。

    Returns
    -------
    float
        通过 ``pyqcd.analysis._plots.get_peak_memory_gb()`` 获得的 GiB 数值
        （上游日志按 GB 显示）。

    Notes
    -----
    将导入放在函数内，避免模块加载时就与 matplotlib 工具链耦合；仅用于
    verbose 路径下打印峰值内存，不参与数值计算。
    """
    from ._plots import get_peak_memory_gb
    return get_peak_memory_gb()
