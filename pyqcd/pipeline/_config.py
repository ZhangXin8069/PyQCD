"""
管线集中配置（照抄冻结蒸馏基线 `config.py`，路径归整到 PyQCD）。

系综：beta6.20_mu-0.2770_ms-0.2400_L24x72（24³×72, a≈0.1053 fm, a⁻¹≈1.874 GeV）。

中文说明（模块级）
------------------
1. 模块定位
   本模块是 ``pyqcd.pipeline`` 的唯一集中配置源：定义默认格点系综、格点尺寸、
   组态 ID 列表、蒸馏/顶点/关联函数/OPE/分析/3pt/4pt 参数、算符 DSL 标签以及
   原始数据路径与输出路径。它只含常量与纯路径构造函数，不读文件、不建目录
   （``conf_data_dir`` 例外：会 ``makedirs`` 组态输出目录）、不依赖 GPU 后端。

2. 背景与算法/约定
   - 系综 ``beta6.20_mu-0.2770_ms-0.2400_L24x72``：24³×72 格点，
     ``ALttc = 0.1053 fm``（格距），``FM2GEV = 0.1973269804``（ℏc，GeV·fm），
     ``A_INV = FM2GEV / ALttc ≈ 1.874 GeV``（a⁻¹）。
   - 动量列表按 ``[Pz, Py, Px]`` 存放，单位 2π/L（格点动量整数）；深/源算符
     默认 P=(0,0,0) 与 P=(0,0,2) 两个动量，对应 ``MOM_SINK_VDV``/``MOM_SINK_VVV``。
   - 蒸馏参数：``NEV = NEV1 = 100``（本征矢数/截断数）；4pt 使用
     ``FOURPT_NEV1 = 60``、``FOURPT_TSEP = 6``、``FOURPT_MOM = [0]``、
     ``FOURPT_SRC_STEP = 2``（源时间步长）。
   - 强子算符采用 sush lqcddb 的算符 DSL（DeGrand–Rossi γ 基），列表元素如
     ``'|'``、``'u'``、``'d^d'``、``'gamma_7'``、``'gamma_5'``、``'gamma_mu'``；
     ``PP_SINK/PP_SRC`` 复用质子，``PN`` 为质子-中子交叉道，``PJN`` 为
     ``P J^mu N`` 三点算符，``PJNNJNP`` 为四点算符组合。
   - 时间分离：``T_SEP = 12``（PJN 3pt）、``T_SEP_3PT = 8``（分析 3pt）。
   - OPE 参数：``DELTA_Z = 24``（z 方向格点数/算符长度范围）、``Z_DIR = 2``
     （z 方向索引：0=x,1=y,2=z）、``OPE_COMPONENTS = [(0,1),(3,0),(3,1)]``
     （三个 Lorentz 分量对，对应 O 组合的 M^{xy;xy}、M^{tx;tx}、M^{ty;ty}）。
   - 精度默认 ``'complex64'``（对应 GPU 管线双倍吞吐；显式切换见 ``_runner``）。
   - 原始数据路径沿用集群约定：``/public/group/lqcd/eigensystem``（本征矢）、
     ``.../perambulators``（轻夸克传播子）、``.../configurations/CLOVER``
     （ILDG 规范组态 ``.lime``）；输出路径归整到仓库根下 ``data/``、``plots/``、
     ``logs/``、``output/``。

3. 主要公开 API 一览（常量 + 路径函数）
   常量：``ENSEMBLE``、``NX/NY/NZ/NT``、``ALttc``、``A_INV``、``FM2GEV``、
   ``CONF_IDS``、``BASE_EIGEN_DIR``/``BASE_PERAM_DIR``/``BASE_GAUGE_DIR``、
   ``EIGEN_DIR``/``PERAM_DIR``/``GAUGE_DIR``、``NEV``/``NEV1``、
   ``MOM_SINK_VDV``/``MOM_SINK_VVV``/``ANALYSIS_MOMENTA``、各强子算符 DSL
   （``PION_*``、``PROTON_*``、``NEUTRON_*``、``PP_*``、``PN_*``、``PJN_*``、
   ``PION3_*``、``PJNNJNP_*``）、``FOURPT_*``、``T_SEP``/``T_SEP_3PT``、
   ``DELTA_Z``/``Z_DIR``/``OPE_COMPONENTS``、``PRECISION``、输出目录
   ``DATA_DIR``/``PLOTS_DIR``/``LOGS_DIR``/``OUTPUT_DIR``。
   函数：
   - ``get_eigen_path(conf_id, t) -> str``：第 t 个时间片本征矢文件路径；
   - ``get_peram_dir(conf_id) -> str``：组态传播子目录；
   - ``get_peram_file(conf_id, d_source, t_source) -> str``：单个传播子片段路径；
   - ``get_gauge_path(conf_id) -> str``：ILDG 规范组态 ``.lime`` 路径；
   - ``conf_data_dir(run_dir, conf_id) -> str``：创建并返回
     ``<run_dir>/data/conf{cid}``。

4. 数据流 / 上下游
   被 ``_runner``、``_steps``、``_tmd9``、``_validate`` 以及
   ``pyqcd.testing`` 各工作流导入。原始数据读取（``readin_*``、``read_gauge_lime``）
   消费这里生成的路径；管线产物写入 ``conf_data_dir`` 返回目录；运行目录根
   来自 ``OUTPUT_DIR``（由 ``reserve_unique_run_dir`` 原子分配）。

5. 最小使用示例
   ::

       from pyqcd.pipeline import _config as cfg
       print(cfg.ENSEMBLE, cfg.NT, cfg.NX, cfg.A_INV)
       eigen = cfg.get_eigen_path(6250, 0)
       gauge = cfg.get_gauge_path(6250)

6. 注意事项与边界
   - ``OUTPUT_DIR``/``DATA_DIR``/``PLOTS_DIR``/``LOGS_DIR`` 基于本文件位置
     上溯两级定位仓库根；移动包目录会改变输出根路径，测试应显式传 ``run_dir``。
   - 原始数据路径是硬编码集群绝对路径（``/public/group/lqcd/...``），本地无
     数据时需通过测试 monkeypatch 或显式参数覆盖，勿直接改常量默认值影响复现。
   - 动量单位是 2π/L 整数；需要物理动量时乘 ``2π/(NX*ALttc)`` 或经
     ``pyqcd.lattice`` 换算工具。
   - ``OPE_COMPONENTS`` 顺序与 ``_steps._LEGACY_OPE_COMBINATION`` 的系数
     ``-O30-O31+2O01`` 对应，修改顺序/内容会改变组合与 cache contract。
   - ``conf_data_dir`` 有文件系统副作用（``makedirs``）；纯路径计算请用
     ``os.path.join(run_dir, 'data', f'conf{cid}')`` 或 ``_strict_conf_path``。
"""
import os

# ═══════════════════════════════════════════════════════════════════
# 格点系综参数
# ═══════════════════════════════════════════════════════════════════

ENSEMBLE = "beta6.20_mu-0.2770_ms-0.2400_L24x72"
NX = 24
NY = 24
NZ = 24
NT = 72
ALttc = 0.1053        # 格距 fm
A_INV = 0.1973269804 / ALttc   # a⁻¹ ≈ 1.874 GeV
FM2GEV = 0.1973269804          # ℏc

# ═══════════════════════════════════════════════════════════════════
# 组态 ID（10 组态）
# ═══════════════════════════════════════════════════════════════════

CONF_IDS = [6250, 6450, 6650, 6850, 7050,
            7250, 7450, 7650, 7850, 8050]

# ═══════════════════════════════════════════════════════════════════
# 数据路径（集群文件系统）
# ═══════════════════════════════════════════════════════════════════

BASE_EIGEN_DIR = "/public/group/lqcd/eigensystem"
BASE_PERAM_DIR = "/public/group/lqcd/perambulators"
BASE_GAUGE_DIR = "/public/group/lqcd/configurations/CLOVER"

EIGEN_DIR = f"{BASE_EIGEN_DIR}/{ENSEMBLE}"
PERAM_DIR = f"{BASE_PERAM_DIR}/{ENSEMBLE}/light"
GAUGE_DIR = f"{BASE_GAUGE_DIR}/{ENSEMBLE}"

# ═══════════════════════════════════════════════════════════════════
# 蒸馏参数
# ═══════════════════════════════════════════════════════════════════

NEV = 100
NEV1 = 100

# ═══════════════════════════════════════════════════════════════════
# 动量列表（[Pz, Py, Px]，单位 2π/L）
# ═══════════════════════════════════════════════════════════════════

MOM_SINK_VDV = [[0, 0, 0], [0, 0, 2]]
MOM_SINK_VVV = [[0, 0, 0], [0, 0, 2]]

ANALYSIS_MOMENTA = {
    'pion':   {'P000': [0, 0, 0], 'P002': [0, 0, 2]},
    'proton': {'P000': [0, 0, 0], 'P002': [0, 0, 2]},
}

# ═══════════════════════════════════════════════════════════════════
# 强子算符（sush lqcddb 算符 DSL，DR 基）
# ═══════════════════════════════════════════════════════════════════

PION_SINK = ['|', 'u^d', 'gamma_5', 'd', '|']
PION_SRC = ['|', 'd^d', 'gamma_5', 'u', '|']

PROTON_SINK = ['|', 'u', 'u', 'gamma_7', 'd', '|']
PROTON_SRC = ['|', 'u^d', 'gamma_7', 'd^d', 'u^d', '|']

NEUTRON_SINK = ['|', 'd', 'd', 'gamma_7', 'u', '|']
NEUTRON_SRC = ['|', 'u^d', 'gamma_7', 'd^d', 'd^d', '|']

PP_SINK, PP_SRC = PROTON_SINK, PROTON_SRC
PN_SINK, PN_SRC = PROTON_SINK, NEUTRON_SRC
NN_SINK, NN_SRC = NEUTRON_SINK, NEUTRON_SRC

PJN_SINK = ['|', 'u', 'u', 'gamma_7', 'd', '|']
PJN_CURR = ['|', 'u^d', 'gamma_mu', 'd', '|']
PJN_SRC = ['|', 'u^d', 'gamma_7', 'd^d', 'd^d', '|']

PION3_SINK = PION_SINK
PION3_CURR = ['|', 'u^d', 'gamma_mu', 'u', '|']
PION3_SRC = PION_SRC

PJNNJNP_SINK = ['|', 'd', 'u', 'gamma_7', 'd', '|']
PJNNJNP_SRC = ['|', 'u^d', 'gamma_7', 'd^d', 'd^d', '|', '|', 'd^d', 'gamma_5', 'u', '|']
PJNNJNP_CURR = ['|', 'u^d', 'gamma_mu', 'd', '|']

FOURPT_NEV1 = 60
FOURPT_TSEP = 6
FOURPT_MOM = [0]
FOURPT_SRC_STEP = 2

# ═══════════════════════════════════════════════════════════════════
# 3pt/4pt 分析参数
# ═══════════════════════════════════════════════════════════════════

T_SEP = 12
T_SEP_3PT = 8

# ═══════════════════════════════════════════════════════════════════
# OPE（胶子算符）参数
# ═══════════════════════════════════════════════════════════════════

DELTA_Z = 24
Z_DIR = 2
OPE_COMPONENTS = [(0, 1), (3, 0), (3, 1)]

# ═══════════════════════════════════════════════════════════════════
# 精度
# ═══════════════════════════════════════════════════════════════════

PRECISION = 'complex64'

# ═══════════════════════════════════════════════════════════════════
# 输出路径（归整到 PyQCD 仓库根）
# ═══════════════════════════════════════════════════════════════════

_PROJECT_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_DIR = os.path.join(_PROJECT_ROOT, 'data')
PLOTS_DIR = os.path.join(_PROJECT_ROOT, 'plots')
LOGS_DIR = os.path.join(_PROJECT_ROOT, 'logs')
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, 'output')


def get_eigen_path(conf_id, t):
    """返回某组态第 ``t`` 个时间片的本征矢二进制文件路径。

    目的
    ----
    按集群 eigensystem 目录约定拼出蒸馏本征矢文件路径，供
    ``readin_eigvecs``/``readin_eigvecs_gpu`` 读取。

    参数
    ----
    conf_id : int or str
        组态编号（如 ``6250``）。
    t : int
        时间片索引（0..NT-1），格式化为三位零填充 ``t000``。

    返回
    ----
    str
        路径 ``<EIGEN_DIR>/<conf_id>/eigvecs_t{t:03d}_{conf_id}``（无扩展名）。

    异常
    ----
    不抛出（纯字符串拼接；``t`` 不可格式化时可能由 f-string 抛异常）。

    Notes
    -----
    只构造字符串，不检查文件是否存在；命名中的 ``t{t:03d}`` 与
    ``readin_eigvecs`` 的文件格式约定配套。
    """
    return f"{EIGEN_DIR}/{conf_id}/eigvecs_t{t:03d}_{conf_id}"


def get_peram_dir(conf_id):
    """返回某组态轻夸克 perambulator 目录路径。

    目的
    ----
    按 perambulators 数据布局给出某组态目录：其下存放 4 个 Dirac 源索引
    × Nt 个时间源的 ``perams.{cid}.{d}.{t}`` 文件，供 peram 读取函数拼接
    查找。

    参数
    ----
    conf_id : int or str
        组态编号。

    返回
    ----
    str
        目录 ``<PERAM_DIR>/<conf_id>``，其下存放
        ``perams.{conf_id}.{d_source}.{t_source}`` 文件。

    异常
    ----
    不抛出（纯字符串拼接）。

    Notes
    -----
    本函数仅拼接路径，不做目录存在性或权限检查。
    """
    return f"{PERAM_DIR}/{conf_id}"


def get_peram_file(conf_id, d_source, t_source):
    """返回单个 perambulator 二进制片段文件路径。

    目的
    ----
    定位 ``perams.{conf_id}.{d_source}.{t_source}``，供读取层按 Dirac 源索引
    与源时间片拼装四点 perambulator。

    参数
    ----
    conf_id : int or str
        组态编号。
    d_source : int
        Dirac 源指标（0..3）。
    t_source : int
        源时间片索引（0..NT-1）。

    返回
    ----
    str
        路径 ``<PERAM_DIR>/<conf_id>/perams.{conf_id}.{d_source}.{t_source}``。

    异常
    ----
    不抛出（纯字符串拼接）。

    Notes
    -----
    命名与 ``pyqcd.tools._io.readin_peram*`` 读取的文件名完全一致；不检查存在性。
    """
    return f"{PERAM_DIR}/{conf_id}/perams.{conf_id}.{d_source}.{t_source}"


def get_gauge_path(conf_id):
    """返回某组态的 ILDG/CLOVER 规范组态 ``.lime`` 文件路径。

    目的
    ----
    按 GAUGE_DIR 与系综命名约定定位规范组态文件（或 ``.lime.contents``
    目录包装），供 ``read_gauge_lime``/ILDG resolver 与梯度流/OPE 输入
    使用。

    参数
    ----
    conf_id : int or str
        组态编号。

    返回
    ----
    str
        路径 ``<GAUGE_DIR>/<ENSEMBLE>_cfg_<conf_id>.lime``；若同名
        ``.lime.contents`` 目录存在，``read_gauge_lime``/ILDG resolver 可自动
        解析到真实二进制记录。

    异常
    ----
    不抛出（纯字符串拼接）。

    Notes
    -----
    ``GAUGE_DIR`` 指向 ``.../configurations/CLOVER/<ENSEMBLE>``；路径仅字符串拼接。
    """
    return f"{GAUGE_DIR}/{ENSEMBLE}_cfg_{conf_id}.lime"


def conf_data_dir(run_dir, conf_id):
    """创建并返回本运行目录下某组态的数据输出目录。

    目的
    ----
    统一管线每步的组态级产物落点：``<run_dir>/data/conf{conf_id}``，并保证
    目录存在，供 VdV/VVV、2pt/3pt/4pt、OPE 等 h5 文件写入。

    参数
    ----
    run_dir : str or os.PathLike
        本轮运行根目录（通常由 ``reserve_unique_run_dir`` 生成）。
    conf_id : int or str
        组态编号。

    返回
    ----
    str
        ``<run_dir>/data/conf<conf_id>`` 的路径字符串，已确保目录存在。

    异常
    ----
    OSError
        目录无法创建（权限/磁盘等）时由 ``os.makedirs`` 抛出。

    Notes
    -----
    - 具有文件系统副作用（``exist_ok=True``）；
    - 严格缓存读取/路径构造路径请用 ``pyqcd.pipeline._tmd9._strict_conf_path``，
      它只拼路径不建目录，避免探测时产生副作用。
    """
    d = os.path.join(run_dir, 'data', f'conf{conf_id}')
    os.makedirs(d, exist_ok=True)
    return d
