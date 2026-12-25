"""04_proton_energy：质子有效能量提取 + 平台拟合 + eff_mass 图（`pyqcd.analysis._proton_energy`）
=============================================================================================

一、模块定位
------------
本模块独立实现参考脚本 ``refer/huangcl/04_proton_energy/code.py`` 的三段式
功能，用于从 2pt 关联函数提取质子/强子有效能量（基态 ``E0``），并在固定
时间窗内做两态/单态拟合与作图：

* **Part 1 compute**：读取 2pt 切片 → 相对时间平移 → 对源时 ``ti`` 平均 →
  重采样（jackknife/bootstrap）→ 保存 ``0_corr2.npy``。
* **Part 2 fit**：对每个重采样样本在 ``[dt_start, dt_end]`` 上做 lsqfit 非线性
  拟合；两态候选 ``C(t)=c0·e^{−E0·t}·(1+c1·e^{−dE·t})`` 与单态候选
  ``C(t)=c0·e^{−E0·t}`` 同时拟合，按 AICc 中位数选择模型 → 保存
  ``1_fit_data.npz`` 与 ``2_fit_report.txt``。
* **Part 3 plot**：画 ``eff_mass.png``：``m_eff(t)=log(C(t)/C(t+1))·unit``
  误差棒 + 拟合 ``E0`` 平台灰色色带（``unit = fm_to_GeV / a`` GeV）。

模块复用 ``pyqcd.analysis`` 内部统计/拟合/图表实现（``_disconnected``、
``_fitter``、``_plots``），并按 ``dir`` 参数支持 x/y/z 三方向动量置换
（``dir='z'`` 时为传统路径与命名，非 z 方向在输出目录追加 ``_<dir>`` 后缀）。

二、物理公式、单位与约定
------------------------
* **方向动量置换**：``EnergyParams.mom_tag`` 延迟导入
  ``._bare_matrix.dir_momentum(Px, Py, Pz, dir)``；x→(Pz,Px,Py)、
  y→(Py,Pz,Px)、z→(Px,Py,Pz)。读取路径中的动量标签为置换后的
  ``Px<px>Py<py>Pz<pz>``，目录前缀仍用 ``momsmear<original Pz><dir>``。
* **2pt 读取与相对时间**：``load_raw_corr`` 读取单组态
  ``twopt_slice_pp_<mom>_eginphase2_Cg5g4_nopol_ss_conf<id>.npy``，形状
  ``(Nt, Nt)``、dtype complex。``compute_corr2`` 预分配
  ``_corr2_rel (Nconf, Nt, dt_max)``：对每个 ``ti ∈ [0, Nt)`` 执行
  ``np.roll(_corr[:, :, ti], shift=-ti, axis=1)[:, :dt_max]``；再对 ``ti``
  轴取均值 ``mean(1)``，得到 ``(Nconf, dt_max)``；经
  ``resample(..., jack, Nsample).real`` 后返回实数组。**注意**：源码
  ``[:, :params.dt_max + 1]`` 的切片上界多写 1，但前一步数组只有
  ``dt_max`` 列，因此实际每行长度为 ``dt_max``（不是 ``dt_max+1``）。
* **重采样样本轴**：``resample(corr, jackknife=jack, Nsample=params.Nsample)``
  在 ``jack=True`` 时返回 delete-one jackknife 样本，样本轴长度为原
  ``Nconf``（``Nsample`` 参数不被使用）；``jack=False`` 时按 bootstrap
  生成 ``Nsample`` 个样本。因此后续 ``do_fit`` 校验
  ``corr2.shape[0] == params.Nsample``，jackknife 模式下应令
  ``Nsample == Nconf``。
* **拟合模型与单位**：模型时间变量 ``t`` 为整数格点时间步（``dt``）：
  * 两态：``C(t) = c0·exp(-E0·t)·(1 + c1·exp(-dE·t))``；
  * 单态：``C(t) = c0·exp(-E0·t)``。
  因而拟合得到的 ``E0``/``dE`` 使用格点时间倒数（格点能量单位），仅在
  ``plot_eff_mass`` 中通过 ``params.unit = fm_to_GeV / a``（默认
  ``0.197/0.1053 ≈ 1.87 GeV``）换算为 GeV。``c0``/``c1`` 为无量纲幅度。
* **AICc 模型选择**：``_aicc_from_reduced_chi2`` 对每个样本计算
  ``AICc_k = reduced_chi2_k · dof_k + 2k + 2k(k+1)/(Ndata - k - 1)``：
  其中 ``reduced_chi2_k`` 是 ``fit`` 输出的 ``chi2/dof``，传入的
  ``dof_k = effective_rank - k``（有效协方差秩减去参数数），分母使用
  ``Ndata - k - 1``。``_akaike_weights`` 以两候选中 ``min(AICc)`` 做平移后
  ``exp(-Δ/2)`` 归一化。最终用两候选有限 AICc 的逐样本中位数
  （``_finite_median``，全非有限时为 ``inf``）决定模型：
  ``median_one < median_two`` → ``one_state``；反之 ``two_state``；
  相等且有限 → ``ambiguous``；全非有限 → ``unavailable``。当
  ``params.model_selection == "two_state"`` 时强制选两态（若两态 AICc
  中位数有限），不做一中位数比较。
* **拟合状态与门控**：``fit``/``fit_identifiability`` 给出可辨识性状态；
  ``fit_status_from_samples`` 汇总为 ``identifiable`` /
  ``prior_constrained`` / ``practically_unidentifiable`` /
  ``statistically_unidentifiable`` / ``partially_identifiable``。仅
  ``identifiable`` 与 ``prior_constrained`` 视为可用于报告与画图色带。
  ``do_fit`` 将状态、原因、模型选择、AICc 样本/中位数、权重、条件数、
  有效秩/样本秩/所需秩和参数级状态写入返回字典与 ``1_fit_data.npz``
  （``status_schema_version=2``）。
* **有效质量图**：``mass = log(C(t)/C(t+1)) · unit``，横坐标
  ``t/a = np.arange(params.dt_max)``（最后一列由 ``roll(-1)`` 周期卷绕）；
  误差棒用 ``sem(mass, jack)``。拟合有效时灰色色带为
  ``E0_mean ± E0_err``（``E0` 已换算 GeV），横跨 ``[dt_start, dt_end]``；
  标题中 ``E0`` 显示为 ``f"{E0_mean:.3f}({E0_err*1e3:.0f})"``（把误差乘
  1e3 取整放入括号），``chi2`` 显示均值。拟合无效时不画色带，并在图底部
  红字写 ``fit unavailable: <reason>``。
* **数组轴序**：输入 ``_corr (Nconf, Nt, Nt)`` complex；``corr2
  (Nsample, dt_max)`` real（样本轴 0、时间轴 1）；``fit_result`` 数组为
  ``(Nsample,)``，元数据为标量/字符串数组。

三、公开 API 一览
-----------------
* ``EnergyParams``：04 参数 dataclass（系综/尺寸/动量/重采样数/``dt_max``/
  格距 ``a``/``fm_to_GeV``/``dir``/``p0``/``model_selection``/拟合窗与坐标
  范围）以及属性 ``Nconf``、``unit``、``mom_tag``。
* ``load_raw_corr(data_root, conf_id, params)``：读取单组态 2pt 切片。
* ``compute_corr2(data_root, params, jack, verbose=True)``：读 2pt → 相对
  时间 → ti 平均 → 重采样，返回 corr2。
* ``energy_model(x, p)`` / ``one_state_energy_model(x, p)``：两态/单态模型。
* ``energy_model_jacobian(x, p)`` /
  ``one_state_energy_model_jacobian(x, p)``：对应闭式参数 Jacobian 字典
  （供 ``lsqfit`` 与拟合可辨识性门使用）。
* ``do_fit(corr2, params, out_dir, jack, verbose=True)``：两态+单态逐样本
  拟合、AICc 模型选择、报告与 NPZ 写出。
* ``plot_eff_mass(corr2, fit_result, params, out_dir, jack, verbose=True)``：
  绘制 ``eff_mass.png``，返回保存路径。
* ``run_energy(data_root, out_root, params, jack=True, parts=(1, 3),
  verbose=True)``：04 全链（``parts[0]`` 控制从哪一步开始）。
* 私有辅助：``_aicc_from_reduced_chi2``、``_akaike_weights``、
  ``_finite_median``、``_fit_status_text``、``_fit_reason_text``。

四、数据流与上下游
------------------
* **上游输入**：``<data_root>/<conf_name>/momsmear<Pz><dir>/<conf_id>/
  twopt_slice_pp_<mom>_eginphase2_Cg5g4_nopol_ss_conf<conf_id>.npy``；
  参数由配置/测试（如 ``test0_energy``、test6 复现脚本）构造。
* **下游产物**（输出目录
  ``<out_root>/<conf_short>/_Pz<Pz>``（``dir='z'``）或
  ``<out_root>/<conf_short>/_Pz<Pz>_<dir>``（非 z））：
  * ``0_corr2.npy``：``(Nsample, dt_max)`` 实数组；
  * ``1_fit_data.npz``：所有参数样本、``chi2``、状态/秩/AICc 元数据；
  * ``2_fit_report.txt``：头部设置、每候选信息、最终拟合对象格式化文本、
    Summary Table；
  * ``eff_mass.png``：有效质量误差棒与 E0 色带。
* **内部依赖**：``._disconnected``（``cov_mat``/``resample``/``sem``/
  ``fit_status_from_samples``）、``._fitter``（``FitParams``/``fit``/
  ``fit_identifiability``/``fit_report_lines``/``make_summary_table``）、
  ``._bare_matrix.dir_momentum``、``._plots``（图色与峰值内存）。
* **调用方**：``pyqcd.pipeline`` 的 04 步、``pyqcd.testing`` 的能量链契约、
  ``data/from-logs/logs/test0_energy`` 与 ``stab1`` 等真实数据实战脚本。

五、最小使用示例
----------------
.. code-block:: python

    from pyqcd.analysis import EnergyParams, run_energy

    params = EnergyParams(
        conf_short="ens_a", conf_name="ens_a", conf_ids=[1000, 1001, 1002],
        Nt=72, Nx=24, Px=0, Py=0, Pz=2, Nsample=3, dt_max=20,
    )
    result = run_energy(
        "data_root", "out_root", params, jack=True, parts=(1, 3),
        verbose=True,
    )
    corr2 = result["corr2"]          # (3, 20)
    fit = result["fit"]              # 含 E0/chi2/fit_status 等
    print(fit["E0"], result["saved"])  # eff_mass.png 路径

六、注意事项、边界与兼容约定
----------------------------
1. **corr2 实际列数**：当前实现中 ``compute_corr2`` 返回的列数为
   ``dt_max``（``_corr2_rel`` 以 ``dt_max`` 分配）；模块顶部旧说明写作
   ``dt_max+1`` 是历史文字，下游形状断言与 NPZ 应以实际数组为准。
   ``do_fit`` 会检查 ``dt_end < corr2.shape[1]``，且要求 ``dt_start``/
   ``dt_end`` 为非布尔整数、``0 <= dt_start <= dt_end``。
2. **输入尺寸约束**：``compute_corr2`` 的切片依赖 ``dt_max <= Nt``（否则给
   ``_corr2_rel[:, ti, :]`` 赋值会形状不匹配）；``EnergyParams`` 构造时不做
   校验。
3. **jackknife 与 ``Nsample``**：``jack=True`` 时 ``resample`` 返回
   ``Nconf`` 个 delete-one 样本，而 ``do_fit`` 要求
   ``corr2.shape[0] == params.Nsample``；常规用法令 ``Nsample == Nconf``。
   若 ``jack=True`` 且 ``Nconf < 2``，``do_fit`` 不进入拟合，返回全 NaN 参数
   与 ``statistically_unidentifiable`` 状态（condition number=inf、
   ``effective_rank=sample_rank=0``、原因包含
   ``"Nconf=... cannot support delete-one jackknife covariance"``）。
4. **两候选必须共享协方差**：``do_fit`` 分别调用 ``fit`` 拟合两态与单态，
   由于输入 ``sub_sample`` 相同，协方差应逐元素一致；若
   ``np.allclose(one_cov, cov, rtol=0.0, atol=0.0)`` 失败会抛
   ``RuntimeError("one- and two-state fits must share covariance")``。
5. **参数键约束**：``params.p0`` 必须恰好包含 ``{"c0","c1","E0","dE"}``
   （否则 ``ValueError``）；单态自动使用 ``{"c0": p0["c0"], "E0": p0["E0"]}``。
   ``model_selection`` 只接受 ``"aicc"`` 与 ``"two_state"``。两者均使用
   固定 ``svdcut=1e-6`` 与闭式 Jacobian；未传 prior。
6. **模型选择边界**：``selected_model`` 可能为 ``one_state`` / ``two_state``
   / ``ambiguous`` / ``unavailable``。选中 ``one_state`` 时结果中的 ``c1``/
   ``dE`` 保持 NaN，``excited_state_status="practically_unidentifiable"``；
   ``ambiguous`` 时所有参数保持 NaN、状态 ``practically_unidentifiable``；
   ``unavailable`` 时状态 ``statistically_unidentifiable``。AICc 权重仅在
   两候选都有限时归一化；一候选中位数有限而另一非有限时，有限候选的
   中位数比较会选择有限者。
7. **状态读取兼容**：``_fit_status_text`` / ``_fit_reason_text`` 适配
   ``np.load`` 读回的 0 维字符串数组与旧 numeric-only 产物：缺少
   ``fit_status`` 时返回 ``"unavailable"``，缺少/多元素 ``fit_reason`` 时
   返回 ``"central fit status is unavailable"``。只有状态精确为
   ``identifiable`` 或 ``prior_constrained`` 时才画 E0 色带并显示数值标题。
8. **目录与断点续跑**：``do_fit`` 与 ``plot_eff_mass`` 不创建 ``out_dir``，
   直接调用前需确保目录存在；``run_energy`` 会创建
   ``<out_root>/<conf_short>/_Pz<Pz>[_<dir>]``。``parts=(start,end)`` 仅使用
   ``start``：``<=1`` 重算 corr2，``<=2`` 重新拟合，``<=3`` 重新画图；
   跳过阶段会读取同目录既有 ``0_corr2.npy`` / ``1_fit_data.npz``（文件缺失
   抛 ``OSError``）。``run_energy`` 的 ``result`` 键为 ``corr2``、``fit``、
   以及阶段 3 时的 ``saved``（单元素列表）。
9. **画图长度匹配**：``plot_eff_mass`` 用 ``np.arange(params.dt_max)`` 作为
   横坐标，要求 ``corr2`` 的列数与 ``params.dt_max`` 一致（否则 matplotlib
   报维度不匹配）；有效质量最后一点为周期卷绕值。
10. **方向输出命名**：``dir='z'`` 时输出目录无后缀以兼容历史路径
    ``_Pz<Pz>``；``x``/``y`` 时追加 ``_x``/``_y``。读取目录始终使用
    ``momsmear{params.Pz}{params.dir}``（前缀用原始 ``Pz``，不是置换后的
    动量标签）。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from ._disconnected import (cov_mat, fit_status_from_samples,
                            resample, sem)
from ._fitter import (FitParams, covariance_effective_rank,
                      covariance_sample_rank, fit, fit_identifiability,
                      fit_report_lines, make_summary_table)


@dataclass
class EnergyParams:
    """04_proton_energy 的全部输入/拟合/画图参数（``@dataclass``）。

    Attributes
    ----------
    conf_short : str
        系综短标识，用于输出目录 ``<out_root>/<conf_short>/...``。
    conf_name : str
        输入数据目录中的系综长名称，用于 ``<data_root>/<conf_name>/...``。
    conf_ids : list
        参与分析的组态编号列表；``Nconf = len(conf_ids)``。
    Nt, Nx : int
        时间与空间（z 方向）格点数。
    Px, Py, Pz : int
        原始动量分量；``mom_tag`` 会按 ``dir`` 置换。
    Nsample : int
        重采样样本数；``do_fit`` 要求 ``corr2.shape[0] == Nsample``。
        jackknife 模式下应等于 ``Nconf``，bootstrap 模式下为生成样本数。
    dt_max : int
        corr2 时间轴长度上限（实际数组长度；也用于有效质量图横坐标
        ``np.arange(dt_max)``）。
    a : float, default 0.1053
        格距（fm）。
    fm_to_GeV : float, default 0.197
        单位换算常数 GeV·fm。
    dir : str, default "z"
        方向 ``"x"`` / ``"y"`` / ``"z"``；参与 ``mom_tag``、读取目录
        ``momsmear{Pz}{dir}`` 与输出目录后缀。
    p0 : dict, default ``{"c0":0.6,"c1":0.6,"E0":1.5,"dE":0.4}``
        两态拟合初值；必须恰好包含 c0/c1/E0/dE 四个键（``do_fit`` 校验）。
    model_selection : str, default "aicc"
        ``"aicc"``（AICc 中位数比较）或 ``"two_state"``（强制两态）。
    dt_start, dt_end : int, default 6, 12
        拟合时间窗 ``[dt_start, dt_end]``（含端点，格点时间步），要求
        ``0 <= dt_start <= dt_end < corr2.shape[1]``。
    xlim : list[float], default ``[2.5, 19.5]``
        ``eff_mass.png`` 横轴范围（t/a）。
    ylim : list[float], default ``[0.5, 2.0]``
        ``eff_mass.png`` 纵轴范围（GeV）。

    Notes
    -----
    dataclass 本身不校验字段；非法值（如 ``dir`` 未知、窗口倒置、
    ``dt_end`` 超界、``p0`` 键不全）分别由下游 ``mom_tag``/``do_fit``
    在使用时抛错。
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
    a: float = 0.1053            # 格距 (fm)
    fm_to_GeV: float = 0.197
    dir: str = 'z'
    p0: dict = field(default_factory=lambda: {
        "c0": 0.6, "c1": 0.6, "E0": 1.5, "dE": 0.4})
    model_selection: str = "aicc"
    dt_start: int = 6
    dt_end: int = 12
    xlim: list = field(default_factory=lambda: [2.5, 19.5])
    ylim: list = field(default_factory=lambda: [0.5, 2.0])

    @property
    def Nconf(self):
        """组态数量属性：``len(self.conf_ids)``。

        Returns
        -------
        int
            ``conf_ids`` 的长度。

        Notes
        -----
        仅计数不检查重复/合法性；``do_fit`` 的 ``jack and Nconf < 2`` 保护与
        ``load_*`` 循环都依赖该属性。
        """
        return len(self.conf_ids)

    @property
    def unit(self):
        """格点能量到 GeV 的换算因子属性：``fm_to_GeV / a``。

        Returns
        -------
        float
            每格点时间步对应的能量（GeV），默认 ``0.197 / 0.1053 ≈ 1.87``。

        Notes
        -----
        拟合本身在格点单位下进行；``plot_eff_mass`` 用该因子把
        ``E0`` 与 ``log(C(t)/C(t+1))`` 换算到 GeV。
        """
        return self.fm_to_GeV / self.a

    @property
    def mom_tag(self):
        """返回当前方向下的动量标签三元组（经 ``dir_momentum`` 置换）。

        Returns
        -------
        tuple[int, int, int]
            ``dir_momentum(Px, Py, Pz, dir)``：x→(Pz,Px,Py)、y→(Py,Pz,Px)、
            z→(Px,Py,Pz)。

        Raises
        ------
        ValueError
            ``dir`` 不是 x/y/z 时由 ``dir_momentum`` 抛出。

        Notes
        -----
        采用属性并在内部延迟导入 ``._bare_matrix.dir_momentum``，避免模块加载
        时的循环导入；``load_raw_corr`` 与 ``plot_eff_mass`` 标题都用它生成
        ``Px<px>Py<py>Pz<pz>``。
        """
        from ._bare_matrix import dir_momentum
        return dir_momentum(self.Px, self.Py, self.Pz, self.dir)


def load_raw_corr(data_root, conf_id, params: EnergyParams) -> np.ndarray:
    """读取单个组态的 2pt 切片数组。

    Parameters
    ----------
    data_root : str
        输入数据根目录。
    conf_id : int / str
        组态编号，用于路径中的编号与文件名。
    params : EnergyParams
        提供 ``conf_name``、``Pz``、``dir`` 与置换后的 ``mom_tag``。

    Returns
    -------
    np.ndarray, shape (Nt, Nt), complex
        从
        ``<data_root>/<conf_name>/momsmear<Pz><dir>/<conf_id>/
        twopt_slice_pp_<Px<p>Py<p>Pz<p>>_eginphase2_Cg5g4_nopol_ss_conf<conf_id>.npy``
        读取的 2pt 切片（两维均为时间轴）。

    Raises
    ------
    FileNotFoundError / OSError
        文件不存在或不可读时由 ``np.load`` 抛出。
    ValueError
        ``params.dir`` 非法时由 ``params.mom_tag`` 抛出。

    Notes
    -----
    目录前缀 ``momsmear{params.Pz}{params.dir}`` 使用原始 ``Pz`` 与方向
    字符串；文件名中的动量标签使用置换后的 ``mom_tag``。
    """
    Px, Py, Pz = params.mom_tag
    mom = f"Px{Px}Py{Py}Pz{Pz}"
    return np.load(os.path.join(
        data_root, params.conf_name, f"momsmear{params.Pz}{params.dir}",
        str(conf_id),
        f"twopt_slice_pp_{mom}_eginphase2_Cg5g4_nopol_ss_conf{conf_id}.npy"))


def compute_corr2(data_root, params: EnergyParams, jack: bool,
                  verbose=True) -> np.ndarray:
    """读取全部组态 2pt，做相对时间平移、源时平均与重采样，返回 corr2。

    Parameters
    ----------
    data_root : str
        输入数据根目录。
    params : EnergyParams
        提供组态列表、``Nt``、``dt_max``、``Nsample``、方向与动量标签。
    jack : bool
        是否使用 delete-one jackknife（False 为 bootstrap，使用
        ``Nsample`` 个样本）。
    verbose : bool, default True
        是否打印阶段起止、2pt 形状。

    Returns
    -------
    np.ndarray, shape (Nconf 或 Nsample, dt_max), dtype float64
        实部关联函数数组。列数为 ``dt_max``：``_corr2_rel`` 以
        ``(Nconf, Nt, dt_max)`` 分配，``[:, :dt_max+1]`` 不会追加第
        ``dt_max`` 列。行数由 ``resample`` 决定：jackknife 为 ``Nconf``，
        bootstrap 为 ``params.Nsample``。

    Raises
    ------
    FileNotFoundError / OSError
        任一组态 2pt 文件缺失（来自 ``load_raw_corr``）。
    ValueError
        若 ``dt_max > Nt``，对 ``_corr2_rel[:, ti, :]`` 赋值会形状不匹配；
        ``params.dir`` 非法时由 ``mom_tag`` 抛出。

    Notes
    -----
    算法：
    1. 预分配 complex ``_corr (Nconf, Nt, Nt)``，逐组态 ``load_raw_corr``；
    2. 对每个 ``ti ∈ [0, Nt)``：
       ``np.roll(_corr[:, :, ti], shift=-ti, axis=1)[:, :dt_max]`` 写入
       ``_corr2_rel[:, ti, :]``；
    3. ``_corr2_ave = _corr2_rel.mean(1)`` 对源时轴平均；
    4. ``resample(_corr2_ave, jack, params.Nsample).real`` 重采样并取实部。
    本函数不写文件（保存 ``0_corr2.npy`` 由 ``run_energy`` 负责），也不做
    ``Nconf >= 2`` 的提前校验（由上游或 fit 层处理）。
    """
    if verbose:
        print("==================== compute corr2 start ====================")

    _corr = np.zeros((params.Nconf, params.Nt, params.Nt), dtype=complex)
    for i, conf_id in enumerate(params.conf_ids):
        _corr[i] = load_raw_corr(data_root, conf_id, params)
    if verbose:
        print("load finish")
        # 已完成全部组态的 2pt 切片读取（shape: (Nconf, Nt, Nt), complex）
        print("2pt shape:", _corr.shape)

    _corr2_rel = np.zeros((params.Nconf, params.Nt, params.dt_max),
                          dtype=complex)
    # 相对时间平移：固定源时 ti，对 sink 轴 roll(-ti) 并截取前 dt_max 项
    for ti in range(params.Nt):
        corr2_shift = np.roll(_corr[:, :, ti], shift=-ti, axis=1)
        _corr2_rel[:, ti, :] = corr2_shift[:, :params.dt_max]

    # 对源时轴求平均；上界多写 1 是历史写法，但 _corr2_rel 仅分配了 dt_max 列
    _corr2_ave = _corr2_rel.mean(1)[:, :params.dt_max + 1]
    # 重采样：jack=True 时输出 Nconf 个 delete-one 样本；jack=False 用 Nsample 个 bootstrap 样本
    corr2 = resample(_corr2_ave, jack, params.Nsample).real

    if verbose:
        print("==================== compute corr2 end ====================")
    return corr2


def energy_model(x, p):
    """两态能量模型：``C(t) = c0·exp(-E0·t)·(1 + c1·exp(-dE·t))``。

    Parameters
    ----------
    x : float or array-like
        时间坐标 ``t``（格点时间步）；内部 ``np.asarray(x, dtype=float64)``。
    p : dict
        参数映射，需包含 ``c0``、``c1``、``E0``、``dE``。

    Returns
    -------
    np.ndarray
        模型预测值，形状与 ``x`` 广播后的数组一致（通常 ``(Ndata,)``）。

    Raises
    ------
    KeyError
        ``p`` 缺少任一所需键时由下标访问抛出。

    Notes
    -----
    基态项 ``c0 exp(-E0 t)`` 与激发态修正 ``c0 c1 exp(-(E0+dE)t)``
    合并写法；模型在格点时间单位下工作，``E0``/``dE`` 未乘物理单位换算。
    """
    dt = np.asarray(x, dtype=np.float64)
    # 基态项 + 激发态修正合并为单表达式；dt 为格点时间步
    return p["c0"] * np.exp(-p["E0"] * dt) * (1 + p["c1"] * np.exp(-p["dE"] * dt))


def energy_model_jacobian(x, p):
    """两态能量模型的闭式参数 Jacobian（返回 ``{param: dC/dparam}`` 字典）。

    Parameters
    ----------
    x : float or array-like
        时间坐标 ``t``（格点时间步）。
    p : dict
        参数 ``c0``、``c1``、``E0``、``dE``。

    Returns
    -------
    dict[str, np.ndarray]
        四个偏导数组，形状同模型输出：
        * ``c0``：``exp(-E0 t)·(1 + c1 exp(-dE t))``；
        * ``c1``：``c0·exp(-E0 t)·exp(-dE t)``；
        * ``E0``：``-t·C(t)``；
        * ``dE``：``-t·c0·c1·exp(-E0 t)·exp(-dE t)``。

    Raises
    ------
    KeyError
        ``p`` 缺少参数键时抛出。

    Notes
    -----
    供 ``lsqfit``/``_fitter`` 的解析 Jacobian 可辨识性门使用；返回字典键必须
    与 ``FitParams.p0`` 的键集合一致（``_model_jacobian_rank`` 会校验）。
    """
    dt = np.asarray(x, dtype=np.float64)
    # 先缓存 exp(-E0 t) 与 exp(-dE t)，避免重复指数运算并构造各偏导
    ground = np.exp(-p["E0"] * dt)
    excited = np.exp(-p["dE"] * dt)
    corr = p["c0"] * ground * (1.0 + p["c1"] * excited)
    return {
        "c0": ground * (1.0 + p["c1"] * excited),
        "c1": p["c0"] * ground * excited,
        "E0": -dt * corr,
        "dE": -dt * p["c0"] * p["c1"] * ground * excited,
    }


def one_state_energy_model(x, p):
    """单态能量候选模型：``C(t) = c0·exp(-E0·t)``。

    Parameters
    ----------
    x : float or array-like
        时间坐标 ``t``（格点时间步）。
    p : dict
        参数 ``c0``、``E0``。

    Returns
    -------
    np.ndarray
        ``p["c0"] * exp(-p["E0"] * t)``，形状与 ``x`` 广播结果一致。

    Notes
    -----
    用于 AICc 模型选择中的简化候选；只有 c0 与 E0 两个自由参数。
    """
    dt = np.asarray(x, dtype=np.float64)
    return p["c0"] * np.exp(-p["E0"] * dt)


def one_state_energy_model_jacobian(x, p):
    """单态能量模型的闭式参数 Jacobian。

    Parameters
    ----------
    x : float or array-like
        时间坐标 ``t``。
    p : dict
        参数 ``c0``、``E0``。

    Returns
    -------
    dict[str, np.ndarray]
        * ``c0``：``exp(-E0 t)``；
        * ``E0``：``-t·c0·exp(-E0 t)``。

    Notes
    -----
    与 ``one_state_fitpa`` 的 ``p0`` 键集合一致，用于解析 Jacobian 可辨识性
    秩检查。
    """
    dt = np.asarray(x, dtype=np.float64)
    exponential = np.exp(-p["E0"] * dt)
    corr = p["c0"] * exponential
    return {"c0": exponential, "E0": -dt * corr}


def _aicc_from_reduced_chi2(reduced_chi2, dof, n_observations, n_params):
    """由逐样本 ``chi2/dof`` 计算 AICc（数组），不把重采样数当观测数。

    Parameters
    ----------
    reduced_chi2 : array-like
        每个样本的约化卡方（来自 ``fit_result["chi2"]``，shape 通常
        ``(Nsample,)``）。
    dof : int / float
        本候选的（有效）自由度，调用方传入 ``effective_rank - n_params``。
    n_observations : int
        观测数据点数 ``Ndata``（不是 ``Nsample``）。
    n_params : int
        候选模型参数个数（两态 4、单态 2）。

    Returns
    -------
    np.ndarray, shape same as reduced_chi2, dtype float64
        对有限 ``reduced_chi2`` 计算
        ``reduced_chi2·dof + 2k + 2k(k+1)/(n_observations-k-1)``；其余元素
        保持 NaN。若 ``n_observations - k - 1 <= 0`` 或 ``dof <= 0``，整个
        数组全返回 NaN。

    Notes
    -----
    * AICc 修正项分母为 ``n_observations - n_params - 1``；这是“观测点数”
      而非重采样样本数。
    * 卡方项用传入的 ``dof`` 把 ``chi2/dof`` 还原为候选的约化范围。
    * 输入非有限值通过 ``np.isfinite`` 掩码跳过，不抛异常。
    """
    reduced_chi2 = np.asarray(reduced_chi2, dtype=np.float64)
    result = np.full(reduced_chi2.shape, np.nan, dtype=np.float64)
    denominator = int(n_observations) - int(n_params) - 1
    if denominator <= 0 or dof <= 0:
        return result
    finite = np.isfinite(reduced_chi2)
    result[finite] = (
        reduced_chi2[finite] * float(dof)
        + 2.0 * float(n_params)
        + 2.0 * float(n_params) * (float(n_params) + 1.0)
        / float(denominator)
    )
    return result


def _akaike_weights(aicc_one, aicc_two):
    """对两个候选的逐样本 AICc 计算归一化 Akaike 权重。

    Parameters
    ----------
    aicc_one, aicc_two : array-like
        两个候选的逐样本 AICc 数组，形状必须相同。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(weight_one, weight_two)``，形状同输入，dtype float64。规则：
        * 两者都有限：以 ``min(one,two)`` 平移后
          ``w_i = exp(-(AICc_i-min)/2) / Σ_j exp(-(AICc_j-min)/2)``；
        * 仅一个有限：有限者权重 1、另一 0；
        * 两者都非有限：均保持 NaN。

    Raises
    ------
    ValueError
        两输入形状不同时抛出
        ``"AICc candidate arrays must have the same shape"``。

    Notes
    -----
    指数前先减去逐元素最小值，避免大幅值 AICc 溢出；返回权重之和在两者
    都有限的样本上为 1。
    """
    one = np.asarray(aicc_one, dtype=np.float64)
    two = np.asarray(aicc_two, dtype=np.float64)
    if one.shape != two.shape:
        raise ValueError("AICc candidate arrays must have the same shape")
    weight_one = np.full(one.shape, np.nan, dtype=np.float64)
    weight_two = np.full(two.shape, np.nan, dtype=np.float64)
    finite_one = np.isfinite(one)
    finite_two = np.isfinite(two)
    only_one = finite_one & ~finite_two
    only_two = finite_two & ~finite_one
    weight_one[only_one], weight_two[only_one] = 1.0, 0.0
    weight_one[only_two], weight_two[only_two] = 0.0, 1.0
    both = finite_one & finite_two
    if np.any(both):
        minimum = np.minimum(one[both], two[both])
        raw_one = np.exp(-0.5 * (one[both] - minimum))
        raw_two = np.exp(-0.5 * (two[both] - minimum))
        normalization = raw_one + raw_two
        weight_one[both] = raw_one / normalization
        weight_two[both] = raw_two / normalization
    return weight_one, weight_two


def _finite_median(values):
    """返回数组有限元素的中位数；没有有限元素时返回 ``inf``。

    Parameters
    ----------
    values : array-like
        输入数值数组（内部转 float64 并展平筛选）。

    Returns
    -------
    float
        ``np.median(finite_values)``，若不存在有限值则为 ``np.inf``。

    Notes
    -----
    ``do_fit`` 用它比较单态/两态 AICc 中位数来选模型；返回 ``inf`` 表示该
    候选无任何可用 AICc 样本。
    """
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else np.inf


def do_fit(corr2: np.ndarray, params: EnergyParams, out_dir: str, jack: bool,
           verbose=True) -> dict:
    """对 corr2 做两态/单态逐样本拟合、AICc 模型选择，并写出 NPZ 与文本报告。

    Parameters
    ----------
    corr2 : np.ndarray, shape (Nsample, Ndt)
        重采样后的 2pt 关联函数（实部），样本轴 0、时间轴 1；须满足
        ``corr2.ndim == 2`` 且 ``corr2.shape[0] == params.Nsample``。
    params : EnergyParams
        提供 ``Nconf``、``Nsample``、``dt_start``、``dt_end``、``p0``、
        ``model_selection``、``conf_short`` 等。
    out_dir : str
        输出目录；需已存在，本函数写 ``1_fit_data.npz`` 与
        ``2_fit_report.txt``。
    jack : bool
        重采样语义；决定 ``sem(..., jack)`` 的误差显示与协方差解释。
    verbose : bool, default True
        是否打印拟合状态、参数均值±sem、写文件提示。

    Returns
    -------
    dict
        以参数名（``c0,c1,E0,dE``）与 ``"chi2"`` 为键的 ``(Nsample,)``
        样本数组，并并入元数据（标量用 0 维 ``np.ndarray``，字符串/列表转为
        固定 dtype 数组）：
        * 状态：``status_schema_version``（=2）、``fit_status``、
          ``fit_reason``、``selected_model``、``one_state_fit_status``、
          ``one_state_fit_reason``、``two_state_fit_status``、
          ``two_state_fit_reason``、``ground_state_status``、
          ``excited_state_status``、``parameter_names``、``parameter_status``、
          ``parameter_reason``；
        * AICc：``aicc_n_observations``、``aicc_one_state``（单态中位数）、
          ``aicc_two_state``（两态中位数）、``aicc_one_state_samples``、
          ``aicc_two_state_samples``、``akaike_weight_one_state``、
          ``akaike_weight_two_state``；
        * 线性代数：``condition_number``、``effective_rank``、
          ``sample_rank``、``required_rank``、``one_state_required_rank``、
          ``two_state_required_rank``。
        若选中 ``one_state``，``c1``/``dE`` 数组保持 NaN；若多数样本失败，
        相应元素为 NaN 且状态/原因记录门控结论。

    Raises
    ------
    ValueError
        ``corr2`` 非二维、样本数不符、``dt_start/dt_end`` 非非布尔整数或
        窗口非法/``dt_end`` 超列界、``model_selection`` 非法，或 ``p0`` 键
        集合不是 ``{"c0","c1","E0","dE"}``。
    RuntimeError
        单态与两态两次 ``fit`` 得到的协方差并非逐元素相等
        （``np.allclose(..., rtol=0, atol=0)`` 失败）。
    OSError
        输出文件不可写。

    Notes
    -----
    1. 拟合窗口 ``x_coor = list(range(dt_start, dt_end + 1))``，从
       ``corr2`` 抽取 ``sub_sample (Nsample, Ndata)``。
    2. 两态 ``FitParams``：``svdcut=1e-6``、闭式 Jacobian；单态同窗口/同
       ``svdcut``、参数仅 c0/E0。两次都调用 ``fit(..., jackknife=jack)``。
    3. 可辨识性：先用两态协方差计算 ``effective_rank``/``sample_rank``，
       再分别经 ``fit_identifiability`` + ``fit_status_from_samples`` 得状态
       与原因。
    4. AICc：``dof_two = effective_rank - 4``、``dof_one = effective_rank - 2``；
       用 ``_aicc_from_reduced_chi2`` 算逐样本 AICc、``_akaike_weights`` 算权重、
       ``_finite_median`` 得中位数；按 ``model_selection`` 规则选模型并组装
       最终 ``fit_result``/``fit_status``/``_fit``。
    5. 报告：``fit_report_lines`` 头部 + 条件数/状态/秩 + 各候选 AICc 中位数 +
       选中模型 ``format(maxline=True)`` + Summary Table
       （``make_summary_table(param_names + ["chi2/dof"], [row])``；参数显示
       ``mean(sem*1e3 取整)``，invalid 时 N/A）。
    6. 元数据写入与返回同一个字典；``np.savez`` 写入参数样本 + 元数据，
       ``dict(np.load(...))`` 可重新读取（字符串/标量均以数组保存）。
    7. ``jack=True`` 且 ``params.Nconf < 2`` 时跳过实际 lsqfit：所有参数与
       chi2 保持 NaN，协方差为零矩阵、条件数 ``inf``、有效秩与样本秩为 0，
       状态经 ``fit_status_from_samples`` 判为 ``statistically_unidentifiable``，
       报告与 NPZ 仍正常写出。
    8. ``out_dir`` 不由本函数创建；直接调用前请 ``os.makedirs(out_dir,
       exist_ok=True)``。
    """
    if verbose:
        print("==================== do_fit start ====================")

    corr2 = np.asarray(corr2)
    if corr2.ndim != 2:
        raise ValueError("corr2 必须为 (Nsample, dt) 二维数组")
    if corr2.shape[0] != params.Nsample:
        raise ValueError("corr2 的样本轴必须等于 params.Nsample")
    for name, value in (("dt_start", params.dt_start),
                        ("dt_end", params.dt_end)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))):
            raise ValueError(f"{name} 必须是非布尔整数")
    if params.dt_start < 0 or params.dt_end < params.dt_start:
        raise ValueError("须满足 0 <= dt_start <= dt_end")
    if params.dt_end >= corr2.shape[1]:
        raise ValueError("dt_end 超出 corr2 的 dt 轴")
    x_coor = list(range(params.dt_start, params.dt_end + 1))
    Ndata = len(x_coor)
    param_names = list(params.p0.keys())

    fit_result = {name: np.full(params.Nsample, np.nan)
                  for name in param_names}
    fit_result["chi2"] = np.full(params.Nsample, np.nan)

    report_lines = fit_report_lines(
        f"Fit Report  : {params.conf_short}", {
            "dt range": f"[{params.dt_start}, {params.dt_end}]",
            "Nsample": params.Nsample,
            "jackknife": jack,
        })

    sub_sample = np.zeros((params.Nsample, Ndata))
    for i, dt in enumerate(x_coor):
        sub_sample[:, i] = corr2[:, dt]

    # 参数校验：模型选择开关与 p0 键集合必须符合 04 工作流契约
    if params.model_selection not in ("aicc", "two_state"):
        raise ValueError("model_selection must be 'aicc' or 'two_state'")
    expected_params = {"c0", "c1", "E0", "dE"}
    if set(param_names) != expected_params:
        raise ValueError(
            "energy p0 must contain exactly c0, c1, E0, and dE")

    two_state_required_rank = len(param_names)
    # 两态拟合配置：固定 svdcut=1e-6，使用闭式 Jacobian（四个参数）
    two_state_fitpa = FitParams(
        p0=params.p0,
        dt_start=params.dt_start,
        dt_end=params.dt_end,
        svdcut=1.0e-6,
        jacobian=energy_model_jacobian,
    )
    # 单态候选：仅 c0/E0 两个参数，与两态共享窗口、svdcut 与 jackknife
    one_state_fitpa = FitParams(
        p0={"c0": params.p0["c0"], "E0": params.p0["E0"]},
        dt_start=params.dt_start,
        dt_end=params.dt_end,
        svdcut=two_state_fitpa.svdcut,
        jacobian=one_state_energy_model_jacobian,
    )
    one_state_required_rank = len(one_state_fitpa.p0)
    selected_model = "unavailable"
    ground_state_status = "statistically_unidentifiable"
    excited_state_status = "statistically_unidentifiable"
    two_state_fit_status = "statistically_unidentifiable"
    one_state_fit_status = "statistically_unidentifiable"
    aicc_one_state = np.full(params.Nsample, np.nan)
    aicc_two_state = np.full(params.Nsample, np.nan)
    weight_one_state = np.full(params.Nsample, np.nan)
    weight_two_state = np.full(params.Nsample, np.nan)
    median_one = np.inf
    median_two = np.inf
    one_state_reason = "one-state fit was not attempted"
    two_state_reason = "two-state fit was not attempted"
    # 统计边界保护：delete-one jackknife 至少需要 2 个组态；否则保持全 NaN 并不进入 lsqfit
    if jack and params.Nconf < 2:
        cov = np.zeros((Ndata, Ndata), dtype=np.float64)
        cond = np.inf
        effective_rank = 0
        sample_rank = 0
        fit_reason = (
            f"Nconf={params.Nconf} cannot support delete-one jackknife "
            "covariance")
        fit_status, fit_reason, _ = fit_status_from_samples(
            fit_result, None, failure_reason=fit_reason)
        one_state_reason = fit_reason
        two_state_reason = fit_reason
        _fit = None
    else:
        # 先拟合两态候选；其协方差同时用于后续有效秩/可辨识性门
        two_state_result, cov, cond, two_state_fit = fit(
            sub_sample, x_coor, energy_model, two_state_fitpa,
            jackknife=jack)
        effective_rank = covariance_effective_rank(
            cov, two_state_fitpa.svdcut)
        sample_rank = covariance_sample_rank(cov)
        two_gate_ok, two_gate_reason = fit_identifiability(
            Ndata, two_state_required_rank, effective_rank,
            sample_rank=sample_rank)
        # 将 central fit 标注与逐样本有限性汇总为候选状态/原因
        two_state_fit_status, two_state_reason, _ = fit_status_from_samples(
            two_state_result, two_state_fit,
            failure_reason=None if two_gate_ok else two_gate_reason)

        # 再按相同窗口拟合单态候选，供 AICc 模型比较
        one_state_result, one_cov, _, one_state_fit = fit(
            sub_sample, x_coor, one_state_energy_model,
            one_state_fitpa, jackknife=jack)
        # 两次拟合必须来自同一数据/协方差构造；不一致说明上游数据或实现异常
        if not np.allclose(one_cov, cov, rtol=0.0, atol=0.0):
            raise RuntimeError("one- and two-state fits must share covariance")
        one_gate_ok, one_gate_reason = fit_identifiability(
            Ndata, one_state_required_rank, effective_rank,
            sample_rank=sample_rank)
        one_state_fit_status, one_state_reason, _ = fit_status_from_samples(
            one_state_result, one_state_fit,
            failure_reason=None if one_gate_ok else one_gate_reason)

        # AICc 的 dof 使用有效协方差秩减去参数数；观测数用 Ndata 而非 Nsample
        two_dof = effective_rank - two_state_required_rank
        one_dof = effective_rank - one_state_required_rank
        aicc_two_state = _aicc_from_reduced_chi2(
            two_state_result["chi2"], two_dof, Ndata,
            two_state_required_rank)
        aicc_one_state = _aicc_from_reduced_chi2(
            one_state_result["chi2"], one_dof, Ndata,
            one_state_required_rank)
        weight_one_state, weight_two_state = _akaike_weights(
            aicc_one_state, aicc_two_state)
        median_one = _finite_median(aicc_one_state)
        median_two = _finite_median(aicc_two_state)

        # 模型选择：two_state 强制两态；aicc 比较两候选有限 AICc 中位数（平局为 ambiguous）
        if params.model_selection == "two_state":
            selected_model = "two_state" if np.isfinite(median_two) else "unavailable"
        # Deltas/BIC-like 比较只比较中位数；等值时若有限标记 ambiguous，全非有限标记 unavailable
        elif median_one < median_two:
            selected_model = "one_state"
        elif median_two < median_one:
            selected_model = "two_state"
        elif np.isfinite(median_one):
            selected_model = "ambiguous"

        if selected_model == "one_state":
            # one_state 选中：只回填 c0/E0/chi2，c1/dE 保持 NaN 并标记激发态不可辨识
            fit_result["c0"][:] = one_state_result["c0"]
            fit_result["E0"][:] = one_state_result["E0"]
            fit_result["chi2"][:] = one_state_result["chi2"]
            fit_status = one_state_fit_status
            fit_reason = (
                "AICc selected one_state; excited-state amplitude and gap "
                "are not supported by this window"
            )
            ground_state_status = one_state_fit_status
            excited_state_status = "practically_unidentifiable"
            _fit = one_state_fit
            if two_state_fit_status in (
                    "identifiable", "prior_constrained",
                    "practically_unidentifiable"):
                two_state_fit_status = "practically_unidentifiable"
                two_state_reason = fit_reason
        elif selected_model == "two_state":
            for name in param_names + ["chi2"]:
            # two_state 选中：四个参数与 chi2 全部回填
                fit_result[name][:] = two_state_result[name]
            fit_status = two_state_fit_status
            fit_reason = two_state_reason
            ground_state_status = two_state_fit_status
            excited_state_status = two_state_fit_status
            _fit = two_state_fit
        elif selected_model == "ambiguous":
            fit_status = "practically_unidentifiable"
        # 两候选 AICc 中位数完全相等：不偏袒任一模型，置参数为 NaN
            fit_reason = "one- and two-state AICc medians are exactly tied"
            ground_state_status = one_state_fit_status
            excited_state_status = "practically_unidentifiable"
            _fit = None
        else:
        # 两候选均无有限 AICc（或全失败）：记录统计不可辨识
            fit_status = "statistically_unidentifiable"
            fit_reason = (
                "neither one- nor two-state candidate has finite AICc; "
                f"one_state={one_state_reason}; two_state={two_state_reason}"
            )
            _fit = None

    if verbose:
        print(f"fit status = {fit_status} ({fit_reason})")
        if fit_status in ("identifiable", "prior_constrained"):
            for name in param_names:
                if np.isfinite(fit_result[name]).all():
                    print(f"{name} = {fit_result[name].mean():.3g} "
                          f"+- {sem(fit_result[name], jack):.3g}")
                else:
                    print(f"{name} = unavailable ({excited_state_status})")
            print(f"chi2 = {fit_result['chi2'].mean():.3g}")
        print(f"two_state_fit_status = {two_state_fit_status} "
              f"({two_state_reason})")
        print(f"fit time: ...")

    report_lines.append("-" * 72)
    report_lines.append(f"condition number = {cond:.3g}")
    report_lines.append(f"fit status = {fit_status}")
    report_lines.append(f"fit reason = {fit_reason}")
    report_lines.append(f"AICc selected model = {selected_model}")
    report_lines.append(
        f"AICc median one-state = {_finite_median(aicc_one_state):.6g}")
    report_lines.append(
        f"AICc median two-state = {_finite_median(aicc_two_state):.6g}")
    report_lines.append(f"ground-state status = {ground_state_status}")
    report_lines.append(f"excited-state status = {excited_state_status}")
    report_lines.append(f"two-state fit status = {two_state_fit_status}")
    report_lines.append(f"two-state fit reason = {two_state_reason}")
    report_lines.append(f"effective covariance rank = {effective_rank}")
    report_lines.append(f"sample covariance rank = {sample_rank}")
    selected_required_rank = (
        one_state_required_rank if selected_model == "one_state"
        else two_state_required_rank)
    report_lines.append(f"required parameter rank = {selected_required_rank}")
    report_lines.append(
        f"candidate parameter ranks = one:{one_state_required_rank}, "
        f"two:{two_state_required_rank}")
    if fit_status not in ("identifiable", "prior_constrained"):
        report_lines.append(f"fit skipped: {fit_reason}")
    report_lines.append("")
    if _fit is not None:
        report_lines.append(_fit.format(maxline=True))
    report_lines.append("")

    report_lines.append("=" * 72)
    report_lines.append("  Summary Table")
    report_lines.append("=" * 72)
    row = []
    if fit_status in ("identifiable", "prior_constrained"):
        for name in param_names:
            if np.isfinite(fit_result[name]).all():
                row.append(f"{fit_result[name].mean():.3f}"
                           f"({sem(fit_result[name], jack) * 1e3:.0f})")
            else:
                row.append("N/A")
        row.append(f"{fit_result['chi2'].mean():.2g}")
    else:
        row.extend(["N/A"] * (len(param_names) + 1))
    report_lines.append(make_summary_table(param_names + ["chi2/dof"], [row]))
    report_lines.append("")

    parameter_status_by_name = {
        "c0": ground_state_status,
        "c1": excited_state_status,
        "E0": ground_state_status,
        "dE": excited_state_status,
    }
    parameter_reason_by_name = {
        "c0": fit_reason,
        "E0": fit_reason,
        "c1": (
            "selected one-state model has no resolved excited amplitude"
            if selected_model == "one_state" else fit_reason
        ),
        "dE": (
            "selected one-state model has no resolved excited-state gap"
            if selected_model == "one_state" else fit_reason
        ),
    }
    # 汇总状态/AICc/秩元数据（schema v2）；字符串列表与标量统一转为 numpy 数组以便保存 npz
    fit_result.update({
        "status_schema_version": np.asarray(2, dtype=np.int64),
        "fit_status": fit_status,
        "fit_reason": fit_reason,
        "selected_model": selected_model,
        "one_state_fit_status": one_state_fit_status,
        "two_state_fit_status": two_state_fit_status,
        "one_state_fit_reason": one_state_reason if not (
            jack and params.Nconf < 2) else fit_reason,
        "two_state_fit_reason": two_state_reason if not (
            jack and params.Nconf < 2) else fit_reason,
        "ground_state_status": ground_state_status,
        "excited_state_status": excited_state_status,
        "parameter_names": np.asarray(param_names),
        "parameter_status": np.asarray([
            parameter_status_by_name[name] for name in param_names
        ]),
        "parameter_reason": np.asarray([
            parameter_reason_by_name[name] for name in param_names
        ]),
        "aicc_n_observations": np.asarray(Ndata, dtype=np.int64),
        "aicc_one_state": np.asarray(median_one, dtype=np.float64),
        "aicc_two_state": np.asarray(median_two, dtype=np.float64),
        "aicc_one_state_samples": aicc_one_state,
        "aicc_two_state_samples": aicc_two_state,
        "akaike_weight_one_state": weight_one_state,
        "akaike_weight_two_state": weight_two_state,
        "condition_number": np.asarray(cond, dtype=np.float64),
        "effective_rank": np.asarray(effective_rank, dtype=np.int64),
        "sample_rank": np.asarray(sample_rank, dtype=np.int64),
        "required_rank": np.asarray(selected_required_rank, dtype=np.int64),
        "one_state_required_rank": np.asarray(
            one_state_required_rank, dtype=np.int64),
        "two_state_required_rank": np.asarray(
            two_state_required_rank, dtype=np.int64),
    })
    # 先写 ASCII 报告，再保存包含样本与元数据的 NPZ（out_dir 须已存在）
    with open(os.path.join(out_dir, "2_fit_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
    np.savez(
        os.path.join(out_dir, "1_fit_data.npz"),
        **fit_result,
    )
    if verbose:
        print(f"report saved to {out_dir}/2_fit_report.txt")
        print(f"fit result saved to {out_dir}/1_fit_data.npz")
        print("==================== do_fit end ====================")
    return fit_result


def _fit_status_text(fit_result):
    """从拟合结果字典读取中心拟合状态字符串（兼容旧产物）。

    Parameters
    ----------
    fit_result : dict
        ``do_fit`` 返回值或 ``np.load`` 读回的 NPZ 字典。

    Returns
    -------
    str
        ``fit_status`` 字段转成的单元素字符串；若键缺失、不可转成单元素数组
        或值不是标量，则返回 ``"unavailable"``。

    Notes
    -----
    用 ``fit_result.get("fit_status")`` + ``np.asarray(...).reshape(-1)``
    处理 0 维字符串数组；对旧 numeric-only 产物不猜测状态。字节串会被
    ``str(bytes)`` 转成 ``"b'...'"``（未显式 decode），画图门控不会匹配
    ``identifiable``，因此也会落到无状态分支。
    """
    value = fit_result.get("fit_status")
    if value is None:
        return "unavailable"
    value = np.asarray(value).reshape(-1)
    if value.size != 1:
        return "unavailable"
    return str(value[0])


def _fit_reason_text(fit_result):
    """从拟合结果字典读取中心拟合状态原因字符串（兼容旧产物）。

    Parameters
    ----------
    fit_result : dict
        拟合结果字典或读回的 NPZ 字典。

    Returns
    -------
    str
        ``fit_reason`` 的单元素字符串；键缺失或数组非标量时返回
        ``"central fit status is unavailable"``。

    Notes
    -----
    供 ``plot_eff_mass`` 在拟合不可用时把原因写到图底部；只读取不修改输入。
    """
    value = fit_result.get("fit_reason")
    if value is None:
        return "central fit status is unavailable"
    value = np.asarray(value).reshape(-1)
    if value.size != 1:
        return "central fit status is unavailable"
    return str(value[0])


def plot_eff_mass(corr2: np.ndarray, fit_result: dict, params: EnergyParams,
                  out_dir: str, jack: bool, verbose=True) -> str:
    """绘制有效质量 ``eff_mass.png``：``m_eff(t)=log(C(t)/C(t+1))·unit``
    误差棒 + 拟合 ``E0`` 平台色带。

    Parameters
    ----------
    corr2 : np.ndarray, shape (Nsample, dt_max)
        重采样后的 2pt 关联函数实数组；列数应与 ``params.dt_max`` 一致
        （横坐标取 ``np.arange(params.dt_max)``）。
    fit_result : dict
        拟合结果字典（``do_fit`` 返回或 NPZ 读回），需含 ``E0``、
        ``chi2``，以及可选的 ``fit_status``/``fit_reason`` 元数据。
    params : EnergyParams
        提供 ``unit``、``jack`` 之外的单位/窗口/动量/坐标范围等
        （``dt_start/dt_end``、``mom_tag``、``dir``、``xlim``、``ylim``）。
    out_dir : str
        输出目录；本函数写入 ``<out_dir>/eff_mass.png``，目录须已存在。
    jack : bool
        传给 ``sem`` 的 jackknife 开关（同时用于有效质量误差与 E0 误差）。
    verbose : bool, default True
        是否打印开始/保存/耗时日志。

    Returns
    -------
    str
        保存路径 ``os.path.join(out_dir, "eff_mass.png")``。

    Raises
    ------
    KeyError
        ``fit_result`` 缺少 ``E0`` 或 ``chi2`` 时抛出。
    ValueError
        ``corr2.shape[1] != params.dt_max`` 导致误差棒横纵坐标长度不匹配等
        matplotlib 校验错误；或 ``params.dir`` 非法（由 ``mom_tag``）。
    OSError
        输出文件不可写。

    Notes
    -----
    1. ``mass = np.log(corr2 / np.roll(corr2, shift=-1, axis=1)) * unit``；
       均值 ``mass.mean(0)``、误差 ``sem(mass, jack)``；最后一列周期卷绕。
    2. ``para_E0 = fit_result["E0"] * unit``；仅当
       ``fit_status in ("identifiable","prior_constrained")`` 且
       ``para_E0`` 与 ``chi2`` 全有限时 ``fit_valid=True``，才会计算
       ``E0_mean = para_E0.mean(0)``、``E0_err = sem(para_E0, jack)`` 并画
       ``fill_between`` 灰色带（标签 ``"Fit E0"``，alpha 0.35，zorder 1）。
    3. 有效时标题含动量/方向、``E0=mean(err*1e3 取整)``、``chi2=mean`` 与
       ``[fit_status]``；无效时标题写 ``fit={status}`` 并在坐标轴底部用红字
       标注 ``fit unavailable: <reason>``。
    4. 固定 ``figsize=(6.4, 4.8), dpi=150``、``set_box_aspect(3/4)``；
       x 轴标签通过 ``fig.supxlabel("t/a")``、y 轴标签通过
       ``fig.supylabel("eff mass (GeV)")`` 设置；保存后关闭 Figure。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ._plots import DEFAULT_PLOT_COLORS

    if verbose:
        print("==================== plot_corr2 start ====================")
    time0 = time.perf_counter()

    # 拟合时 E0 为格点单位；乘 unit=fm_to_GeV/a 转 GeV 后再画色带与标题
    para_E0 = fit_result["E0"] * params.unit
    chi2 = fit_result["chi2"]
    fit_status = _fit_status_text(fit_result)

    mass = np.log(corr2 / np.roll(corr2, shift=-1, axis=1)) * params.unit
    mass_mean = mass.mean(0)
    mass_err = sem(mass, jack)

    # 仅显式可辨识/prior 约束且 E0、chi2 全有限时才显示平台色带与数值标题
    fit_valid = (fit_status in ("identifiable", "prior_constrained")
                 and np.isfinite(para_E0).all()
                 and np.isfinite(chi2).all())
    if fit_valid:
        E0_mean = para_E0.mean(0)
        E0_err = sem(para_E0, jack)
        chi2_mean = chi2.mean(0)
    else:
        E0_mean = E0_err = chi2_mean = np.nan

    # 平台色带边界：E0 均值 ± sem（无效时两者均为 NaN，不参与绘制分支）
    band_down = E0_mean - E0_err
    band_up = E0_mean + E0_err

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    color = DEFAULT_PLOT_COLORS[0]
    x_vals = np.arange(params.dt_max)
    ax.errorbar(x_vals, mass_mean, yerr=mass_err,
                fmt="x", color=color, ecolor=color, capsize=0,
                markersize=7, markeredgewidth=1.8, linewidth=1.2, zorder=3)

    x_band = np.array([params.dt_start, params.dt_end])
    Px, Py, Pz = params.mom_tag
    if fit_valid:
        # 灰色 E0 平台带横跨拟合时间窗 [dt_start, dt_end]，置于数据下层
        ax.fill_between(x_band, [band_down, band_down], [band_up, band_up],
                        color="gray", alpha=0.35, linewidth=0, zorder=1,
                        label="Fit E0")
        E0_str = f"{E0_mean:.3f}({E0_err * 1e3:.0f})"
        title = (f"P=({Px},{Py},{Pz}) [{params.dir}], E0={E0_str}, "
                 f"chi2={chi2_mean:.2f} [{fit_status}]")
    else:
        title = (f"P=({Px},{Py},{Pz}) [{params.dir}], "
                 f"fit={fit_status}")
        # 拟合无效时在坐标轴底部红字标注失败原因（兼容旧 NPZ 状态）
        ax.text(0.5, 0.08, f"fit unavailable: {_fit_reason_text(fit_result)}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color="darkred")
    ax.set_title(title, fontsize=12)
    ax.set_xlim(params.xlim[0], params.xlim[1])
    ax.set_ylim(params.ylim[0], params.ylim[1])
    ax.set_box_aspect(3 / 4)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="upper right", fontsize=8)

    fig.supxlabel("t/a", fontsize=16)
    fig.supylabel("eff mass (GeV)", fontsize=16)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "eff_mass.png")
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"plot saved to {save_path}")
        print(f"plot done, time: {time.perf_counter() - time0:.2f}s")
        print("==================== plot_corr2 end ====================")
    return save_path


def run_energy(data_root, out_root, params: EnergyParams, jack: bool = True,
               parts=(1, 3), verbose=True) -> dict:
    """04_proton_energy 全链入口：compute corr2 → fit → eff_mass 图，
    支持按 ``dir`` 方向输出与 ``parts`` 断点续跑。

    Parameters
    ----------
    data_root : str
        输入数据根目录（布局见模块文档）。
    out_root : str
        输出根目录；本函数创建
        ``<out_root>/<conf_short>/_Pz<Pz>``（``dir='z'``）或
        ``..._Pz<Pz>_<dir>``（x/y）。
    params : EnergyParams
        全部物理/拟合/画图参数。
    jack : bool, default True
        是否使用 jackknife 重采样/标准误语义。
    parts : tuple[int, int], default (1, 3)
        阶段控制，仅读取 ``parts[0]``：``<=1`` 计算 corr2，``<=2`` 拟合，
        ``<=3`` 画图；大于对应阶段时从既有文件读取。
    verbose : bool, default True
        是否打印加载/保存/耗时/内存日志。

    Returns
    -------
    dict
        * ``"corr2"``：``compute_corr2`` 返回或读回的数组；
        * ``"fit"``：``do_fit`` 返回/读回的拟合字典；
        * ``"saved"``：仅当 ``parts[0] <= 3`` 时存在，为
          ``[eff_mass.png 保存路径]`` 的单元素列表。

    Raises
    ------
    ValueError
        由 ``compute_corr2``/``do_fit`` 传播的参数或形状校验错误。
    FileNotFoundError / OSError
        输入 2pt 缺失或断点阶段要读取的
        ``0_corr2.npy`` / ``1_fit_data.npz`` 缺失。
    RuntimeError
        两态/单态协方差不一致（来自 ``do_fit``）。

    Notes
    -----
    * 输出目录名：``suffix = f"_{params.dir}" if params.dir != 'z' else ""``；
      即 z 保持历史 ``_Pz<Pz>``，x/y 追加后缀以区分三方向产物。
    * 阶段 1 保存 ``0_corr2.npy`` 并打印峰值内存（来自
      ``_plots.get_peak_memory_gb``）；阶段 2 保存 ``1_fit_data.npz`` 与
      ``2_fit_report.txt``（由 ``do_fit``）；阶段 3 生成 ``eff_mass.png``。
    * ``parts[1]`` 未被使用；断点逻辑完全按 ``parts[0] <= N`` 判断。
    * 本函数不修改输入文件，输出目录自动 ``os.makedirs(..., exist_ok=True)``。
    """
    # z 方向保持历史目录名 _Pz<Pz>；x/y 方向追加 _x/_y 后缀避免三方向互相覆盖
    suffix = f"_{params.dir}" if params.dir != 'z' else ""
    out_dir = os.path.join(out_root, params.conf_short,
                           f"_Pz{params.Pz}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    result = {}

    # 阶段 1：重新计算 corr2；否则读取既有 0_corr2.npy 以复用结果
    if parts[0] <= 1:
        time0 = time.perf_counter()
        corr2 = compute_corr2(data_root, params, jack, verbose=verbose)
        # 保存相对时间平均并重采样后的 corr2（实际列数 = params.dt_max）
        np.save(os.path.join(out_dir, "0_corr2.npy"), corr2)
        if verbose:
            print(f"corr2 saved to {out_dir}/0_corr2.npy")
            from ._plots import get_peak_memory_gb
            print(f"Peak Memory: {get_peak_memory_gb():.3f} GB")
            print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
    else:
        corr2 = np.load(os.path.join(out_dir, "0_corr2.npy"))
        if verbose:
            print("===== skip compute corr2, loading corr2 from file =====")
            print(f"corr2 loaded, shape: {corr2.shape}")
    result["corr2"] = corr2

    # 阶段 2：重新拟合（写 1_fit_data.npz / 2_fit_report.txt）；否则只读取 NPZ
    if parts[0] <= 2:
        time0 = time.perf_counter()
        fit_result = do_fit(corr2, params, out_dir, jack, verbose=verbose)
        if verbose:
            print(f"spend time: {time.perf_counter() - time0:.2f}s\n")
    else:
        fit_result = dict(np.load(os.path.join(out_dir, "1_fit_data.npz")))
    result["fit"] = fit_result

    # 阶段 3：重画 eff_mass.png（parts[0] > 3 时跳过）
    if parts[0] <= 3:
        result["saved"] = [plot_eff_mass(corr2, fit_result, params, out_dir,
                                         jack, verbose=verbose)]
    return result
