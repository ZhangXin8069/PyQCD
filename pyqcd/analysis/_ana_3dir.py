"""05_ana_3dir 三方向差异分析（`pyqcd.analysis._ana_3dir`）
==========================================================

一、模块定位
------------
本模块独立实现参考脚本
``refer/huangcl/05_ana_3dir_diff_sem/code_ana_3dir_diff_sem.py``：给定输入
数据根目录与系综标识，读取 x/y/z 三个空间方向及平均（``ave``）的 ratio
（3pt/2pt 比值）与 corr2（2pt 关联函数），计算有效质量、三方向有效质量之间
的归一化协方差（相关系数矩阵），并输出 ratio / corr2 / eff_mass 三类直方图
（图例标注 ``mean±sem``）。它属于分析子包中的“数据路径 → 分析 → 作图”端到端
工作流模块，不做拟合，也不依赖参考库运行时。

二、数据布局、公式与统计约定
----------------------------
* **输入目录结构**（约定）::

      <data_root>/<conf_short>/Pz<Pz>/{x,y,z,ave}_dir/ratio.npy
      <data_root>/<conf_short>/Pz<Pz>/corr2_{x,y,z,ave}.npy

  ratio 形状 ``(Nsample, Ntsep, Ntins, Nz)``，corr2 形状
  ``(Nsample, Ntsep)``；axis=0 为 bootstrap/jackknife 样本轴，axis=1 为
  ``t_sep``（``dt``），axis=2 为插入时间 ``t_ins``（``dtau``，物理上
  ``0 <= dtau <= dt``），axis=3 为 ``z``（0..Nx-1）。

* **输出目录结构**：由 ``DirParams`` 管理，自动创建::

      <out_root>/<conf_short>/ratio/          # ratio 直方图
      <out_root>/<conf_short>/corr2/          # corr2 直方图
      <out_root>/<conf_short>/eff_mass/       # eff_mass 直方图
      <out_root>/<conf_short>/ana_3dir_summary.json

* **有效质量公式**：对每个方向、每个样本逐时间点计算
  ``m_eff(t) = log(C(t) / C(t+1))``，实现为
  ``np.log(C / np.roll(C, shift=-1, axis=1))``。由于使用 ``np.roll``，最后
  一列是周期卷绕值（``C(Nt-1+1)=C(0)``），**没有物理意义**，但保留该列以
  维持与 corr2 相同的 ``(Nsample, Ntsep)`` 形状。结果未乘格距/能量换算因子，
  为格点单位下的无量纲有效质量（调用方若需 GeV 可自行乘 ``fm2GeV/a``）。
* **相关系数矩阵**：固定取 ``params.dt`` 时间切片，把 x/y/z 三个方向的
  eff_mass 样本拼成 ``(Nsample, 3)`` 矩阵，用
  ``cov_mat(arr, jackknife=jackknife)`` 得到 ``cov, cond``；再按
  ``corr[i,j] = cov[i,j] / sqrt(cov[i,i]·cov[j,j])`` 归一化为相关系数矩阵。
  ``cond`` 为 ``cov_mat`` 返回的条件数（具体定义见 ``_disconnected.cov_mat``）。
  ``ave`` 方向不参与 3×3 相关矩阵。
* **直方图与统计**：每组样本的 ``mean`` 直接用 ``vals.mean()``；标准误调用
  ``sem(vals, jackknife=jackknife)``（``sem`` 位于 ``_disconnected``，本模块
  约定采用 jackknife 形式并在调用处显式传 ``jackknife`` 开关）。图例文字格式
  ``"{label} {mean:.3g}({sem:.3g})"``。所有方向共享横轴范围
  ``[vmin - 15% span, vmax + 15% span]``（全等时边距 0.5），分箱数
  ``int(sqrt(len(第一组样本)))``，柱体 ``alpha=0.35``、同色描边。
  histogram 图不显示 y 轴科学计数法的额外格式化（matplotlib 默认）。
* **数据类型/单位**：输入 ratio/corr2 通常为 float64（必要时复数的实部已在
  上游处理）；``_dir`` 数据按原样读入。有效质量单位取决于输入 corr2 的
  时间单位（未做任何换算）。输出 JSON 中 numpy 数组转为 Python list/float。

三、公开 API 一览
-----------------
* ``DEFAULT_PLOT_COLORS``：三方向+平均 4 色调色板（直方图只用前 3 色）。
* ``DIRS`` / ``DIRS_3``：方向列表常量（含/不含 ``ave``）。
* ``AnaParams``：分析参数 dataclass（系综、动量、dt、dtau、z）。
* ``DirParams``：输入/输出路径管理 dataclass，属性：
  ``read_base``、``ratio_read_dir``、``corr2_read_dir``（输入路径，创建无
  副作用）；``_save_base``、``ratio_save_dir``、``corr2_save_dir``、
  ``eff_mass_save_dir``（输出路径，访问时自动 ``os.makedirs(...,
  exist_ok=True)``）。
* ``load_ratio(dirpa, verbose=True)``：读取 4 个方向 ratio.npy 的 dict。
* ``load_corr2(dirpa, verbose=True)``：读取 4 个方向 corr2_*.npy 的 dict。
* ``compute_eff_mass(corr2_data, verbose=True)``：由 corr2 计算有效质量 dict。
* ``normalized_cov(eff_mass_data, dt, jackknife=False)``：返回
  ``(corr_mat, cov_mat, cond)``。
* ``plot_histogram(data_dict, save_dir, jackknife, xlabel="value",
  title_prefix="", filename_prefix="hist", verbose=True)``：通用直方图函数，
  返回各组 ``{mean, sem, n}`` 汇总。
* ``plot_ratio_histogram`` / ``plot_corr2_histogram`` /
  ``plot_eff_mass_histogram``：按 ``AnaParams`` 切片三方向数据并调用
  ``plot_histogram``。
* ``analyze_3dir(data_root, out_root, params, jackknife=False, verbose=True)``：
  顶层入口：加载 → 分析 → 作图 → 写 ``ana_3dir_summary.json`` 并返回汇总。
* 私有辅助 ``_summarize_slice``：单样本切片的 ``{mean, sem, n}`` 汇总。

四、数据流与上下游
------------------
* **上游**：输入数据由 02_ratio / 关联函数分析或 ``makedata`` 合成数据生成，
  放在 ``data_root`` 下的规定目录树；路径完全由参数注入，本模块不硬编码
  系综/数据目录。
* **内部依赖**：``._disconnected.sem`` 与 ``._disconnected.cov_mat``（统计
  基元）；matplotlib 延迟导入并强制 Agg 后端。
* **下游**：写入每个直方图 PNG（``ratio/ hist_ratio_P{Pz}_z{z}_tsep{dt}_tins{dtau}.png``、
  ``corr2/hist_corr2_P{Pz}_tsep{dt}.png``、
  ``eff_mass/hist_eff_mass_P{Pz}_tsep{dt}.png``）与
  ``<out_root>/<conf_short>/ana_3dir_summary.json``；供
  ``data/from-logs/logs/test0/run-local.sh`` 等回归测试与报告读取。
  返回的 summary 字典与 JSON 内容一致（``time_s`` 为实际耗时）。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis._ana_3dir import AnaParams, analyze_3dir

    params = AnaParams(
        conf_short="ens_a", Px=0, Py=0, Pz=2,
        dt=8, dtau=4, z=2,
    )
    summary = analyze_3dir(
        data_root="data_root", out_root="out_root",
        params=params, jackknife=True, verbose=True,
    )
    print(summary["correlation"]["matrix"])
    print(summary["eff_mass_mean"]["x"][:5])

六、注意事项、边界与兼容约定
----------------------------
1. **周期卷绕尾点**：``compute_eff_mass`` 最后一列由 ``np.roll`` 卷绕产生，
   后续取 dt 时应避开 ``dt == Ntsep-1``；本模块不做裁剪。
2. **方向和切片**：``load_ratio`` / ``load_corr2`` 会读取 ``DIRS`` 中全部 4 个
   方向（含 ``ave``）；但三个直方图与 3×3 相关矩阵只用 ``DIRS_3=["x","y","z"]``。
   ``summary["eff_mass_mean"]`` / ``eff_mass_sem"]`` 则包含 4 个方向（含
   ``ave``），其中 ``eff_mass_sem`` 以 ``sem(..., jackknife=jackknife)`` 计算。
3. **路径副作用**：``DirParams`` 的 ``_save_base`` 及三个 ``*_save_dir``
   属性在每次访问时都会 ``os.makedirs(..., exist_ok=True)``；``read_base`` /
   ``*_read_dir`` 只拼路径、不创建目录。``analyze_3dir`` 开始时的 verbose
   打印会提前触发输出目录创建。
4. **直方图输出目录**：``plot_histogram`` 自身不创建 ``save_dir``；直接调用时
   需确保目录已存在，否则保存失败（``analyze_3dir`` 通过 ``DirParams`` 属性
   保证目录已建好）。
5. **异常来源**：数据文件缺失由 ``np.load`` 抛 ``FileNotFoundError``；
   ratio 数组维数不足/切片越界在 ``plot_*_histogram`` 或 ``analyze_3dir``
   索引时报 ``IndexError``；``normalized_cov`` 在协方差对角为零时会产生
   NaN（未显式拦截）。本模块不吞异常。
6. **输出字段稳定性**：``summary`` 的键（``params``、``jackknife``、
   ``histograms``、``eff_mass_mean``、``eff_mass_sem``、``correlation``、
   ``time_s``）与内部子键是测试断言契约；JSON 使用 ``json.dump(..., indent=2)``，
   不含自定义编码器，依赖所有值已转为 Python 原生类型。
7. **``Px/Py`` 仅用于标题与 summary**：实际文件路径只含 ``Pz``；切片选择使用
   ``params.dt/dtau/z``，三方向相关矩阵使用 ``params.dt``。``dtau``/``z``
   在 corr2/eff_mass 图中不参与（corr2、eff_mass 无 dtau/z 轴）。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from ._disconnected import sem, cov_mat

# 默认画图配色（三方向 + 平均）
DEFAULT_PLOT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

DIRS = ["x", "y", "z", "ave"]
DIRS_3 = ["x", "y", "z"]


@dataclass
class AnaParams:
    """05 三方向差异分析的参数集合（``@dataclass``）。

    Attributes
    ----------
    conf_short : str
        系综短标识；参与输入路径 ``<data_root>/<conf_short>/Pz<Pz>`` 与输出
        路径 ``<out_root>/<conf_short>``。
    Px, Py, Pz : int
        动量标签；用于文件路径中的 ``Pz`` 以及标题/summary 记录
        （``Px``/``Py`` 不参与文件名）。
    dt : int
        选定的 ``t_sep``（ratio 第 1 个时间轴 / corr2 时间轴）索引，用于三张
        直方图切片与三方向有效质量相关矩阵计算。
    dtau : int
        选定的插入时间 ``t_ins`` 索引，仅用于 ratio 直方图切片。
    z : int
        选定的 z 坐标索引，仅用于 ratio 直方图切片。

    Notes
    -----
    本类无校验逻辑；索引越界会在下游 numpy 切片时抛 ``IndexError``。
    """

    conf_short: str
    Px: int
    Py: int
    Pz: int
    dt: int          # t_sep
    dtau: int        # t_ins（满足 0 <= dtau <= dt）
    z: int           # z 坐标


@dataclass
class DirParams:
    """输入/输出路径管理器（``@dataclass``）。

    Parameters
    ----------
    data_root : str
        输入数据根目录，其下包含 ``<conf_short>/Pz<Pz>/`` 结构。
    out_root : str
        输出根目录，产物写入 ``<out_root>/<conf_short>/<ratio|corr2|
        eff_mass>/`` 与同级的 ``ana_3dir_summary.json``。
    conf_short : str
        系综短标识。
    Pz : int
        动量大小，用于定位 ``Pz<Pz>`` 输入子目录。

    Notes
    -----
    除 ``_save_base`` 与三个 ``*_save_dir`` 属性在访问时会创建目录外，其余
    属性均为纯路径拼接；输出目录的创建是幂等的（``exist_ok=True``）。
    """

    data_root: str
    out_root: str
    conf_short: str
    Pz: int

    @property
    def read_base(self):
        """输入数据基目录 ``<data_root>/<conf_short>/Pz<Pz>``。

        Returns
        -------
        str
            该系综/动量对应的输入目录路径（不创建目录）。

        Notes
        -----
        ``ratio_read_dir`` 与 ``corr2_read_dir`` 都直接复用此路径。
        """
        # 输入基目录：<data_root>/<conf_short>/Pz<Pz>（ratio 与 corr2 共用）
        return os.path.join(self.data_root, self.conf_short, f"Pz{self.Pz}")

    @property
    def ratio_read_dir(self):
        """ratio 数据的读取目录（等于 :attr:`read_base`）。

        Returns
        -------
        str
            ``<data_root>/<conf_short>/Pz<Pz>``；其下应有
            ``{x,y,z,ave}_dir/ratio.npy``。
        """
        return self.read_base

    @property
    def corr2_read_dir(self):
        """corr2 数据的读取目录（等于 :attr:`read_base`）。

        Returns
        -------
        str
            ``<data_root>/<conf_short>/Pz<Pz>``；其下应有
            ``corr2_{x,y,z,ave}.npy``。
        """
        return self.read_base

    @property
    def _save_base(self):
        """输出根目录 ``<out_root>/<conf_short>``（不存在则创建）。

        Returns
        -------
        str
            创建后的目录路径；每次访问都会调用 ``os.makedirs(..., exist_ok=True)``。

        Notes
        -----
        属性和类名以下划线开头是私有辅助；``analyze_3dir`` 直接用
        ``dirpa._save_base`` 写 summary JSON。
        """
        # 输出基目录：<out_root>/<conf_short>；访问该属性即确保目录存在
        d = os.path.join(self.out_root, self.conf_short)
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def ratio_save_dir(self):
        """ratio 直方图输出目录 ``<out_root>/<conf_short>/ratio``。

        Returns
        -------
        str
            目录路径；访问时自动创建（``exist_ok=True``）。
        """
        d = os.path.join(self._save_base, "ratio")
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def corr2_save_dir(self):
        """corr2 直方图输出目录 ``<out_root>/<conf_short>/corr2``。

        Returns
        -------
        str
            目录路径；访问时自动创建（``exist_ok=True``）。
        """
        d = os.path.join(self._save_base, "corr2")
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def eff_mass_save_dir(self):
        """有效质量直方图输出目录 ``<out_root>/<conf_short>/eff_mass``。

        Returns
        -------
        str
            目录路径；访问时自动创建（``exist_ok=True``）。
        """
        d = os.path.join(self._save_base, "eff_mass")
        os.makedirs(d, exist_ok=True)
        return d


def load_ratio(dirpa: DirParams, verbose=True):
    """读取 x/y/z/ave 四个方向的 ratio 数组。

    Parameters
    ----------
    dirpa : DirParams
        提供 ``ratio_read_dir``。
    verbose : bool, default True
        是否打印每个方向的加载路径与数组形状。

    Returns
    -------
    dict[str, np.ndarray]
        键为 ``"x"``、``"y"``、``"z"``、``"ave"``；值为对应
        ``<ratio_read_dir>/<dir>_dir/ratio.npy``，形状约定
        ``(Nsample, Ntsep, Ntins, Nz)``。

    Raises
    ------
    FileNotFoundError
        任一方向文件缺失时由 ``np.load`` 抛出；不捕获。

    Notes
    -----
    读取顺序为模块常量 ``DIRS``；返回的数组保持文件原始 dtype。
    """
    ratio_data = {}
    for _dir in DIRS:
        # ratio 路径：<ratio_read_dir>/<dir>_dir/ratio.npy，依次读 x/y/z/ave
        load_path = os.path.join(dirpa.ratio_read_dir, f"{_dir}_dir", "ratio.npy")
        ratio = np.load(load_path)
        if verbose:
            print(f"===== loading ratio ({_dir}) from: {load_path} =====")
            print(f"  ratio ({_dir}) loaded, shape: {ratio.shape}")
        ratio_data[_dir] = ratio
    return ratio_data


def load_corr2(dirpa: DirParams, verbose=True):
    """读取 x/y/z/ave 四个方向的 corr2 数组。

    Parameters
    ----------
    dirpa : DirParams
        提供 ``corr2_read_dir``。
    verbose : bool, default True
        是否打印每个文件的加载路径与形状。

    Returns
    -------
    dict[str, np.ndarray]
        键为 ``"x"``、``"y"``、``"z"``、``"ave"``；值为
        ``<corr2_read_dir>/corr2_<dir>.npy``，形状约定
        ``(Nsample, Ntsep)``。

    Raises
    ------
    FileNotFoundError
        任一文件缺失时由 ``np.load`` 抛出。

    Notes
    -----
    与 :func:`load_ratio` 不同，corr2 文件名前缀为 ``corr2_`` 而非子目录。
    """
    corr2_data = {}
    for _dir in DIRS:
        # corr2 路径：<corr2_read_dir>/corr2_<dir>.npy
        load_path = os.path.join(dirpa.corr2_read_dir, f"corr2_{_dir}.npy")
        corr2 = np.load(load_path)
        if verbose:
            print(f"===== loading corr2 ({_dir}) from: {load_path} =====")
            print(f"  corr2 ({_dir}) loaded, shape: {corr2.shape}")
        corr2_data[_dir] = corr2
    return corr2_data


def compute_eff_mass(corr2_data: dict, verbose=True) -> dict:
    """由 corr2 样本计算各方向的有效质量 ``m_eff(t) = log(C(t)/C(t+1))``。

    Parameters
    ----------
    corr2_data : dict[str, np.ndarray]
        键为方向，值形状 ``(Nsample, Ntsep)``。
    verbose : bool, default True
        是否打印各方向输出形状。

    Returns
    -------
    dict[str, np.ndarray]
        键同输入；值为 ``np.log(C / np.roll(C, shift=-1, axis=1))``，形状
        ``(Nsample, Ntsep)``，dtype 通常 float64。最后一列为周期卷绕值，
        无物理意义但保留以维持 shape。

    Raises
    ------
    本函数不显式抛异常；负数/零 corr2 会产生 NaN/inf（numpy RuntimeWarning）。

    Notes
    -----
    ``np.roll(C, shift=-1, axis=1)`` 在位置 ``t`` 给出 ``C(t+1)``，
    ``t=Ntsep-1`` 处取 ``C(0)``。本模块不做时间方向裁剪，也不乘格距换算
    因子（无量纲格点有效质量）。
    """
    if verbose:
        print("===== computing effective mass =====")
    eff_mass_data = {}
    for _dir in DIRS:
        _corr2 = corr2_data[_dir]
        # m_eff(t)=log(C(t)/C(t+1))；roll(-1) 使位置 t 取 C(t+1)，末列为周期卷绕值
        mass = np.log(_corr2 / np.roll(_corr2, shift=-1, axis=1))
        eff_mass_data[_dir] = mass
        if verbose:
            print(f"  eff_mass ({_dir}) computed, shape: {mass.shape}")
    if verbose:
        print("===== eff mass computation end =====")
    return eff_mass_data


def normalized_cov(eff_mass_data: dict, dt: int, jackknife: bool = False):
    """计算指定 dt 下三个方向有效质量的归一化协方差（相关系数矩阵）。

    Parameters
    ----------
    eff_mass_data : dict[str, np.ndarray]
        键至少包含 ``"x"``、``"y"``、``"z"``；值为 ``(Nsample, Ntsep)``。
    dt : int
        取 ``eff_mass_data[d][:, dt]`` 作为当前时间切片。
    jackknife : bool, default False
        传给 ``cov_mat(arr, jackknife=jackknife)`` 的重采样语义开关。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        * ``corr_mat``：形状 ``(3, 3)``，``cov[i,j]/sqrt(cov[i,i]·cov[j,j])``；
        * ``cov_mat``：形状 ``(3, 3)`` 的样本协方差矩阵；
        * ``cond``：``_disconnected.cov_mat`` 返回的条件数（float）。

    Raises
    ------
    本函数不显式抛异常；``dt`` 越界由 numpy 索引抛 ``IndexError``；协方差
    对角为零时除以零会得到 NaN/inf（numpy 警告）。

    Notes
    -----
    方向顺序固定为 ``DIRS_3 = ["x", "y", "z"]``，与返回矩阵的 0/1/2 轴对应；
    ``ave`` 方向不参与。``cov_mat`` 返回的 ``cond`` 具体定义以其实现为准。
    """
    # 固定 dt 切片，把 x/y/z 三方向样本并排成 (Nsample, 3) 矩阵
    arr = np.column_stack([eff_mass_data[_dir][:, dt] for _dir in DIRS_3])
    cov, cond = cov_mat(arr, jackknife=jackknife)
    # 归一化协方差：corr[i,j] = cov[i,j]/(std_i*std_j)
    diag_std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(diag_std, diag_std)
    return corr, cov, cond


def _summarize_slice(vals, jackknife: bool):
    """汇总单个一维样本切片的均值、标准误与样本数。

    Parameters
    ----------
    vals : np.ndarray, shape (N,)
        某一方向/某一切的样本数组（通常为 ``float64``）。
    jackknife : bool
        传给 ``sem(vals, jackknife=jackknife)`` 的重采样语义开关。

    Returns
    -------
    dict
        ``{"mean": float(vals.mean()), "sem": float(sem(vals,
        jackknife=jackknife)), "n": int(vals.shape[0])}``。

    Notes
    -----
    仅用于 ``plot_histogram`` 的图例/返回汇总；不做非空校验
    （空数组 ``mean`` 会给出 nan 警告并返回 nan）。
    """
    return {"mean": float(vals.mean()),
            "sem": float(sem(vals, jackknife=jackknife)),
            "n": int(vals.shape[0])}


def plot_histogram(data_dict: dict, save_dir: str, jackknife: bool,
                   xlabel: str = "value", title_prefix: str = "",
                   filename_prefix: str = "hist", verbose=True) -> dict:
    """绘制通用多组直方图并返回各组统计汇总。

    Parameters
    ----------
    data_dict : dict[str, np.ndarray]
        键为图例标签（如 ``"x_dir"``），值为一维样本数组；各组的样本长度
        可以不同，但共用第一组的样本长度决定分箱数与直方图横轴范围。
    save_dir : str
        输出目录；**本函数不创建该目录**，调用方须保证已存在。
    jackknife : bool
        传给 ``_summarize_slice``/``sem`` 的开关。
    xlabel : str, default "value"
        横轴标签，字号 14。
    title_prefix : str, default ""
        图标题前缀；最终标题追加 ``", Nsample={len(第一组样本)}"``。
    filename_prefix : str, default "hist"
        输出文件名前缀，实际保存为 ``<save_dir>/<filename_prefix>.png``。
    verbose : bool, default True
        是否打印绘图进度与每组 mean/sem 汇总。

    Returns
    -------
    dict[str, dict]
        ``{label: {"mean": float, "sem": float, "n": int}}``，用于上层 summary
        与报告；键顺序与 ``data_dict`` 一致。

    Raises
    ------
    ValueError
        ``data_dict`` 为空时 ``min`` 无输入（由内建函数抛出）。
    KeyError / IndexError
        ``sem_fn`` 调用或数组索引失败时传播；路径不可写由 matplotlib 抛出。

    Notes
    -----
    1. 对每组计算 ``_summarize_slice``，图例文字为
       ``f"{label} {mean:.3g}({sem:.3g})"``。
    2. 共同横轴范围：``vmin/vmax`` 取全部组的最小/最大，边距
       ``(vmax-vmin)*0.15``（若 ``vmax==vmin`` 则取 0.5），分箱数
       ``int(np.sqrt(len(第一组)))``。
    3. 柱体画法：``hist(vals, bins=n_bins, range=x_range, color=..., alpha=0.35,
       edgecolor=同色, linewidth=0.8)``，颜色按 ``DEFAULT_PLOT_COLORS`` 循环。
    4. 使用 Agg 后端、150 dpi、figsize=(10,6)；保存后关闭 Figure。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if verbose:
        print(f"===== plotting histogram: {filename_prefix} =====")

    colors = DEFAULT_PLOT_COLORS
    labels = list(data_dict.keys())

    # 统一转 float64 一维样本数组，保持 data_dict 插入顺序作为图例顺序
    all_vals = [np.asarray(v, dtype=np.float64) for v in data_dict.values()]
    summaries = {label: _summarize_slice(vals, jackknife)
                 for label, vals in zip(labels, all_vals)}

    vmin = min(v.min() for v in all_vals)
    vmax = max(v.max() for v in all_vals)
    margin = (vmax - vmin) * 0.15 if vmax > vmin else 0.5
    x_range = (vmin - margin, vmax + margin)
    # 分箱数取第一组样本数的平方根；所有组共享该分箱数与 x 范围
    n_bins = int(np.sqrt(len(all_vals[0])))

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for i, label in enumerate(labels):
        color = colors[i % len(colors)]
        _mean = summaries[label]["mean"]
        _sem = summaries[label]["sem"]
        label_text = f"{label} {_mean:.3g}({_sem:.3g})"
        # 半透明叠加直方图，图例显示 mean(sem)
        ax.hist(all_vals[i], bins=n_bins, range=x_range,
                color=color, alpha=0.35, edgecolor=color,
                linewidth=0.8, label=label_text)

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("frequency", fontsize=14)
    ax.set_title(f"{title_prefix}, Nsample={len(all_vals[0])}", fontsize=13)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"{filename_prefix}.png")
    fig.savefig(save_path, bbox_inches="tight")
    if verbose:
        print(f"  saved: {save_path}")
    plt.close(fig)

    if verbose:
        print("  Summary (mean(sem)):")
        for _label, _s in summaries.items():
            print(f"    {_label}: {_s['mean']:.3g}({_s['sem']:.3g})")
        print(f"===== {filename_prefix} plot end =====")
    return summaries


def plot_ratio_histogram(ratio_data: dict, anapa: AnaParams,
                         save_dir: str, jackknife: bool, verbose=True) -> dict:
    """提取 ratio 指定 ``(dt, dtau, z)`` 切片的三个方向数据并绘制直方图。

    Parameters
    ----------
    ratio_data : dict[str, np.ndarray]
        ``load_ratio`` 返回的字典，数组形状 ``(Nsample, Ntsep, Ntins, Nz)``。
    anapa : AnaParams
        提供 ``dt``、``dtau``、``z`` 索引及动量标签。
    save_dir : str
        ratio 直方图输出目录（应由 ``DirParams.ratio_save_dir`` 保证存在）。
    jackknife : bool
        传给 ``plot_histogram``。
    verbose : bool, default True
        传给 ``plot_histogram``。

    Returns
    -------
    dict[str, dict]
        ``plot_histogram`` 的三组汇总，键为 ``"x_dir"``、``"y_dir"``、
        ``"z_dir"``。

    Raises
    ------
    IndexError
        切片索引超界时抛出；文件缺失已在上游 ``load_ratio`` 抛出。

    Notes
    -----
    * 只使用 ``DIRS_3=["x","y","z"]``，不画 ``ave``。
    * 标题：``P=({Px},{Py},{Pz}), tsep={dt}, tins={dtau}, z={z}``。
    * 文件名：``hist_ratio_P{Pz}_z{z}_tsep{dt}_tins{dtau}.png``。
    """
    # 从 (Nsample, Ntsep, Ntins, Nz) 抽取三方向的一维样本切片
    data_dict = {f"{_dir}_dir": ratio_data[_dir][:, anapa.dt, anapa.dtau, anapa.z]
                 for _dir in DIRS_3}
    title = (f"P=({anapa.Px},{anapa.Py},{anapa.Pz}), "
             f"tsep={anapa.dt}, tins={anapa.dtau}, z={anapa.z}")
    filename = (f"hist_ratio_P{anapa.Pz}_z{anapa.z}"
                f"_tsep{anapa.dt}_tins{anapa.dtau}")
    return plot_histogram(data_dict, save_dir, jackknife,
                          xlabel="ratio value", title_prefix=title,
                          filename_prefix=filename, verbose=verbose)


def plot_corr2_histogram(corr2_data: dict, anapa: AnaParams,
                         save_dir: str, jackknife: bool, verbose=True) -> dict:
    """提取 corr2 指定 ``dt`` 切片的三个方向数据并绘制直方图。

    Parameters
    ----------
    corr2_data : dict[str, np.ndarray]
        ``load_corr2`` 返回的字典，形状 ``(Nsample, Ntsep)``。
    anapa : AnaParams
        使用其 ``dt`` 与 ``Pz``。
    save_dir : str
        corr2 直方图输出目录（应由 ``DirParams.corr2_save_dir`` 创建）。
    jackknife : bool
        传给 ``plot_histogram``。
    verbose : bool, default True
        是否打印绘图日志。

    Returns
    -------
    dict[str, dict]
        三方向样本汇总（``x_dir``/``y_dir``/``z_dir``）。

    Notes
    -----
    标题 ``corr2, Pz={Pz}, tsep={dt}``；文件名
    ``hist_corr2_P{Pz}_tsep{dt}.png``；横轴标签固定 ``"corr2 value"``。
    """
    data_dict = {f"{_dir}_dir": corr2_data[_dir][:, anapa.dt]
                 for _dir in DIRS_3}
    title = f"corr2, Pz={anapa.Pz}, tsep={anapa.dt}"
    filename = f"hist_corr2_P{anapa.Pz}_tsep{anapa.dt}"
    return plot_histogram(data_dict, save_dir, jackknife,
                          xlabel="corr2 value", title_prefix=title,
                          filename_prefix=filename, verbose=verbose)


def plot_eff_mass_histogram(eff_mass_data: dict, anapa: AnaParams,
                            save_dir: str, jackknife: bool, verbose=True) -> dict:
    """提取有效质量指定 ``dt`` 切片的三个方向数据并绘制直方图。

    Parameters
    ----------
    eff_mass_data : dict[str, np.ndarray]
        ``compute_eff_mass`` 返回的字典，形状 ``(Nsample, Ntsep)``。
    anapa : AnaParams
        使用其 ``dt`` 与 ``Pz``。
    save_dir : str
        eff_mass 直方图输出目录（应由 ``DirParams.eff_mass_save_dir`` 创建）。
    jackknife : bool
        传给 ``plot_histogram``。
    verbose : bool, default True
        是否打印绘图日志。

    Returns
    -------
    dict[str, dict]
        三方向有效质量样本汇总。

    Notes
    -----
    标题 ``eff_mass, Pz={Pz}, tsep={dt}``；文件名
    ``hist_eff_mass_P{Pz}_tsep{dt}.png``；横轴标签固定
    ``"effective mass"``；最后一列 dt 若被选中仍为周期卷绕值。
    """
    data_dict = {f"{_dir}_dir": eff_mass_data[_dir][:, anapa.dt]
                 for _dir in DIRS_3}
    title = f"eff_mass, Pz={anapa.Pz}, tsep={anapa.dt}"
    filename = f"hist_eff_mass_P{anapa.Pz}_tsep{anapa.dt}"
    return plot_histogram(data_dict, save_dir, jackknife,
                          xlabel="effective mass", title_prefix=title,
                          filename_prefix=filename, verbose=verbose)


def analyze_3dir(data_root: str, out_root: str, params: AnaParams,
                 jackknife: bool = False, verbose=True) -> dict:
    """三方向差异分析顶层入口：加载数据 → 计算有效质量/相关系数 → 画图 → 写 JSON。

    Parameters
    ----------
    data_root : str
        输入数据根目录（其下为 ``<conf_short>/Pz<Pz>/`` 结构）。
    out_root : str
        输出根目录（保存 ``<conf_short>/ratio|corr2|eff_mass`` 直方图与
        ``ana_3dir_summary.json``）。
    params : AnaParams
        分析参数：系综标识、动量、切片 ``dt/dtau/z``。
    jackknife : bool, default False
        是否采用 jackknife 语义调用 ``sem``/``cov_mat``。
    verbose : bool, default True
        是否打印路径、协方差/相关矩阵与耗时。

    Returns
    -------
    dict
        汇总字典，字段：
        * ``params``：``conf_short/Px/Py/Pz/dt/dtau/z``；
        * ``jackknife``：bool；
        * ``histograms``：``{"ratio": ..., "corr2": ..., "eff_mass": ...}``，
          各为 ``plot_*_histogram`` 的 ``{方向: {mean, sem, n}}`` 汇总；
        * ``eff_mass_mean`` / ``eff_mass_sem``：``{x,y,z,ave: list[float]}``
          （对样本轴 ``mean(0)`` / ``sem(..., jackknife=...)``，时长 ``Ntsep``）；
        * ``correlation``：``{"matrix": 3x3 list, "cov": 3x3 list,
          "cond": float}``；
        * ``time_s``：整个函数耗时（秒，float）。

    Raises
    ------
    FileNotFoundError
        任一 ratio/corr2 文件缺失（来自 ``load_ratio`` / ``load_corr2``）。
    IndexError
        ``params.dt``/``dtau``/``z`` 越界。
    OSError
        输出目录或 JSON 无法写入。

    Notes
    -----
    执行顺序：
    1. 构造 ``DirParams``；verbose 打印 ``ratio_read_dir`` /
       ``corr2_read_dir`` / 三个保存目录（这些属性访问会创建输出目录）；
    2. ``load_ratio`` → ``load_corr2`` → ``compute_eff_mass``；
    3. 生成三张直方图；保存各自汇总；
    4. 以 ``params.dt`` 计算 ``normalized_cov(eff_mass_data, params.dt,
       jackknife)``，verbose 下打印 3×3 协方差、条件数与两两方向相关系数；
    5. 构造 ``summary`` 并用 ``json.dump(summary, f, indent=2)`` 写入
       ``<out_root>/<conf_short>/ana_3dir_summary.json``，返回同一字典。
    * 本函数只读输入，不修改输入数组；``summary`` 中 ``eff_mass_mean`` /
      ``eff_mass_sem`` 包含 ``ave`` 方向，而 ``correlation`` 仅 x/y/z。
    """
    time0 = time.perf_counter()
    dirpa = DirParams(data_root=data_root, out_root=out_root,
                      conf_short=params.conf_short, Pz=params.Pz)
    if verbose:
        print(f"ratio_read_dir: {dirpa.ratio_read_dir}")
        print(f"corr2_read_dir: {dirpa.corr2_read_dir}")
        print(f"ratio_save_dir: {dirpa.ratio_save_dir}")
        print(f"corr2_save_dir: {dirpa.corr2_save_dir}")
        print(f"eff_mass_save_dir: {dirpa.eff_mass_save_dir}")
        print("jackknife:", jackknife)

    ratio_data = load_ratio(dirpa, verbose=verbose)
    corr2_data = load_corr2(dirpa, verbose=verbose)
    eff_mass_data = compute_eff_mass(corr2_data, verbose=verbose)

    ratio_summary = plot_ratio_histogram(ratio_data, params,
                                         dirpa.ratio_save_dir, jackknife,
                                         verbose=verbose)
    corr2_summary = plot_corr2_histogram(corr2_data, params,
                                         dirpa.corr2_save_dir, jackknife,
                                         verbose=verbose)
    eff_mass_summary = plot_eff_mass_histogram(eff_mass_data, params,
                                               dirpa.eff_mass_save_dir,
                                               jackknife, verbose=verbose)

    # 三方向有效质量在 params.dt 处的 3x3 协方差与相关系数矩阵
    corr_mat, cov, cond = normalized_cov(eff_mass_data, params.dt, jackknife)
    if verbose:
        print("===== normalized covariance (correlation) of eff_mass =====")
        print(f"  Pz={params.Pz}, tsep={params.dt}")
        print(f"  covariance matrix (shape={cov.shape}):")
        print(cov)
        print(f"  condition number: {cond:.3f}")
        print("  correlation matrix:")
        print(corr_mat)
        for i in range(3):
            for j in range(i + 1, 3):
                print(f"    corr({DIRS_3[i]}_dir, {DIRS_3[j]}_dir) = {corr_mat[i, j]:.4f}")
        print("===== normalized cov end =====\n")

    summary = {
        "params": {
            "conf_short": params.conf_short,
            "Px": params.Px, "Py": params.Py, "Pz": params.Pz,
            "dt": params.dt, "dtau": params.dtau, "z": params.z,
        },
        "jackknife": bool(jackknife),
        "histograms": {
            "ratio": ratio_summary,
            "corr2": corr2_summary,
            "eff_mass": eff_mass_summary,
        },
        "eff_mass_mean": {d: eff_mass_data[d].mean(0).tolist()
                          for d in DIRS},
        "eff_mass_sem": {d: sem(eff_mass_data[d], jackknife=jackknife)
                         .tolist() for d in DIRS},
        "correlation": {
            "matrix": corr_mat.tolist(),
            "cov": cov.tolist(),
            "cond": float(cond),
        },
        "time_s": float(time.perf_counter() - time0),
    }
    # 汇总写入 <out_root>/<conf_short>/ana_3dir_summary.json（与返回 dict 相同）
    summary_path = os.path.join(dirpa._save_base, "ana_3dir_summary.json")
    import json
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"summary saved: {summary_path}")
        print(f"total time: {summary['time_s']:.2f}s")
        print("job finish")
    return summary
