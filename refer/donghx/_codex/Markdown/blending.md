# Blending 基底、Perambulator 与四维 Gradient Flow

核对日期 **2026-12-14**。本文记录 C24P29、E32P29、F32P30 的 connected light-quark 梯度流生产所用输入，以及精确低模、施密特正交压缩和高模噪声在普通 perambulator 中的对应关系。2026-12-14 补充 C24P29、F32P30 的 BI 异常向量筛选及其在 HYP quark PDF 收缩中的修正规则。

## 1. 生产数据地址与数组格式

| Ensemble | Eigenvector 根目录 | Light perambulator 根目录 |
|---|---|---|
| C24P29（\(24^3\times72\)） | `/nexdata/project/lqcd/sush/eigensystem/beta6.20_mu-0.2770_ms-0.2400_L24x72` | `/beegfs/group-bak/lqcd/sush/perambulators/beta6.20_mu-0.2770_ms-0.2400_L24x72/light` |
| E32P29（\(32^3\times64\)） | `/nexdata/project/lqcd/sush/eigensystem/beta6.308_mu-0.2510_ms-0.2170_u00.859727_u0s0.954467_L32x64` | `/nexdata/project/lqcd/sush/perambulators/beta6.308_mu-0.2510_ms-0.2170_u00.859727_u0s0.954467_L32x64/light` |
| F32P30（\(32^3\times96\)） | `/nexdata/project/lqcd/sush/eigensystem/beta6.41_mu-0.2295_ms-0.2050_L32x96` | `/nexdata/project/lqcd/sush/perambulators/beta6.41_mu-0.2295_ms-0.2050_L32x96/light` |

C24P29 后续补算优先使用上表的 BeeGFS 地址。2026-11-30 的 \(n_z=\pm3\) 批次同时记录了 fallback 路径 `/nexdata/project/lqcd/sush/perambulators/beta6.20_mu-0.2770_ms-0.2400_L24x72/light`。冻结清单共有 840 个组态–flow 任务行，其中 707 行用 BeeGFS，133 行保留 Nexdata。重现该批应逐行使用 `peram_root`。[C24P29 清单生成代码](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l24x72_B_Pm3_matched_radius_20261130/freeze_plan.py:49)

~~~text
eigensystem/<ensemble>/<conf>/<conf>_t<sigma:03d>_<TAG>.npy
perambulators/<ensemble>/light/<conf>/t<t_src:03d>_<TAG>.npy
~~~

这里的根目录若已包含 ensemble 或 `light/`，只接剩余后缀。时间三位补零，按各自 \(N_t\) 取模。生产读取的是完整普通 perambulator 文件 `tNNN_<TAG>.npy`。同目录还可能有 `tNNN_tsinkNNN_gen_...` 等不同算符或轴定义的产物，匹配时使用精确文件名和 shape。

~~~text
C24P29  e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12
E32P29  e100_s[100, 200, 400, 700, 1100]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n200_V1_hpy
F32P30  e100_s[100, 200, 400, 600, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n400_V1_stout_smear_20_0.12
~~~

| Ensemble | Eigenvector 文件形状 \((\mathrm{mode},z,y,x,\mathrm{color})\) | Perambulator 单源时形状 \((t_{\rm sink},s_{\rm sink},s_{\rm src},\mathrm{mode}_{\rm sink},\mathrm{mode}_{\rm src})\) | 插入端 / 核子源汇（2026-12-02 记录） |
|---|---|---|---|
| C24P29 | `(650,24,24,24,3)` | `(72,4,4,650,650)` | 650 / 150 |
| E32P29 | `(400,32,32,32,3)` | `(64,4,4,400,400)` | 400 / 200 |
| F32P30 | `(600,32,32,32,3)` | `(96,4,4,400,400)` | 400 / 200 |

上表使用各组 `conf=10000` 的 `t000` 文件做只读 NPY 文件头核验，全部为 `complex128`。源时记录在 perambulator 文件名中，第一轴遍历该源时的各个汇时。F32P30 基底文件保存 400 个高模 noise，但普通 perambulator 按前 400 列生成，该批梯度流使用其中前 200 个 noise。核子源汇的 150 / 200 列都是精确区和压缩区的并集。

输入定义见 [C24P29](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l24x72_B_Pm3_matched_radius_20261130/reference/flow_common.py:29)、[E32P29](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x64_B_rf025_front50_20261127/reference/flow_common_l32x64.py:29)、[F32P30](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x96_B_rf025_front50_20261127/reference/flow_common_l32x96.py:29)。

## 2. 三部分基底怎样生成

在每个原始时间片 \(\sigma\) 上，先求带空间规范链的三维协变 Laplacian 的低本征模 \(u_k\)，使 \(-\nabla^2_{\rm 3D}u_k=\lambda_k u_k\)。精确在这里指逐个保留数值求得的低本征模。Blending 按固定顺序拼接三部分，

$$
V(\sigma)=[V_{\rm exact}(\sigma),V_{\rm comp}(\sigma),V_{\rm noise}(\sigma)].
$$

| Ensemble | 精确低模 | 用于压缩的五个原始谱块 | Gram–Schmidt 后保留（原文件） | 高模补空间维数 | Noise 保存 / 该批插入使用 |
|---|---:|---|---:|---:|---:|
| C24P29 | 50 | 100, 200, 300, 500, 800 | 100 | \(24^3\cdot3-1950=39522\) | 500 / 500 |
| E32P29 | 100 | 100, 200, 400, 700, 1100 | 100 | \(32^3\cdot3-2600=95704\) | 200 / 200 |
| F32P30 | 100 | 100, 200, 400, 600, 800 | 100 | \(32^3\cdot3-2200=96104\) | 400 / 200 |

1. **精确部分。**按谱顺序保留最低的 50 或 100 列。求解范围还包含五个用于压缩的谱块，因此对应的低本征问题分别覆盖 1950、2600、2200 个模。两端的精确模式仍通过实际 Dirac 求逆传播。
2. **施密特正交化压缩部分。**五个谱块分别压缩，每块保存 20 列，由两个交错子空间各贡献 10 列。代码用 `Ctype='BI'`，先按谱分块，再按声明的交错规则划分子空间。对每个子空间中的复随机系数做 Gram–Schmidt 投影和归一化，再用它们线性组合该子空间的原始本征向量。若该子空间的原始本征向量矩阵为 \(U_r\)，则 \(V_r=U_r C_r\)，构造目标为 \(C_r^\dagger C_r=I\)。可读 F32P30 历史入口 `compress_matrix_V3` 逐步构造所需的正交组合。E32P29 入口调用 `compress_matrix_V4`，在每个子空间先构造完整正交框架，再抽出所需列。
3. **高模 Noise 部分。**`creat_noise` 生成复随机坐标向量，实部、虚部分别从 \([-1,1)\) 采样。先投掉所有已求低模（包括压缩时未保留的低模方向），同时投掉此前接纳的高模 noise，再对剩余向量归一化。可写为 \(\eta_j=\mathcal N[(I-U_{\rm low}U_{\rm low}^\dagger-\sum_{i<j}\eta_i\eta_i^\dagger)\xi_j]\)，其中 \(\mathcal N\) 表示归一化。C24P29 的可读扩展脚本读取既有 `n250` 文件，保留前 150 列及已有 250 个 noise，再追加正交的 250 个。E32P29 的可读入口每次生成 40 个候选并抽取一个，重复到 200 个。

C24P29 和 F32P30 的基底标签为 `stout_smear_20_0.12`。E32P29 标签为 `hpy`，可读生成入口中调用涂抹的行已注释，具体输入场沿该次运行的输入路径追溯。现有脚本说明构造方法，其内容和生产文件标签只能追溯到上述层级。F32P30 可读的早期 V3 压缩源码写出 `n200`，本次读回的生产文件确为 600 列 `n400`，其扩展批次的原始 seed、完整随机日志和冻结生成版本仍待追溯。检查新基底时用 \(\max |V^\dagger V-I|\) 独立核对 Gram 矩阵，现有 `noise.check()` 的部分分支不足以覆盖全部复数误差。

生成入口见 [C24P29 基底扩展](/public/home/sush/EasyDistillation/work/eigenvectors.beta6.20_mu-0.2770_ms-0.2400_L24x72.py:71)、[E32P29 基底](/public/home/sush/EasyDistillation/work/eigenvectors.beta6.308_mu-0.2510_ms-0.2170_u00.859727_u0s0.954467_L32x64.py:28)、[F32P30 历史压缩](/public/home/sush/EasyDistillation/work/compress_noise.py:30)、[随机投影与 Gram–Schmidt](/public/home/sush/EasyDistillation/work/noise.py:144)。

## 3. 三部分怎样进入普通 Perambulator

给定轻夸克 Clover Dirac 算符 \(D_f\)，在源时间 \(t_s\) 对每个选入的基底列和四个源自旋求解

$$
D_f X_{m s}(x;t_s)=\delta_{t_x,t_s}V_m(\boldsymbol x,t_s)\,e_s.
$$

随后在每个汇时 \(t\) 用同一批配对基底做空间及颜色求和，得到

$$
\mathcal T_f(t,t_s)=V^\dagger(t)D_f^{-1}(t,t_s)V(t_s).
$$

磁盘上保存的是一个带自旋和时间轴的**块矩阵**。两个 mode 轴都按 exact、compressed、noise 排列，因此有 \(3\times3\) 个扇区块，包括 exact–compressed、exact–noise、compressed–noise 等交叉传播。三个扇区的源向量均经过求逆，noise 的随机性来自基底采样。收缩时按同一 mode 排列读取相应矩形子块。

| Ensemble | 源/汇 mode 的零起点区间 | 可读 light 生成入口中的裸质量与 \(c_{\rm SW}\) |
|---|---|---|
| C24P29 | exact `[0:50]`，compressed `[50:150]`，noise `[150:650]` | \(-0.2770,\ 1.160920226\) |
| E32P29 | exact `[0:100]`，compressed `[100:200]`，noise `[200:400]` | \(-0.2510,\ 1.150051390151\) |
| F32P30 | exact `[0:100]`，compressed `[100:200]`，noise `[200:400]` | \(-0.2295,\ 1.141151096\) |

可读 light 生产入口均设置费米子时间反周期边界 `t_boundary=-1`，采用 double complex contraction 和 Clover multigrid。如采用 MRHS，一次可送入同一基底列的四个源自旋。三个入口都调用 `stout_smear(1, 0.125, 4)` 来准备 Dirac 求解所用链。基底生成时的谱与涂抹、Dirac 求逆时的规范链、插入算符的 gradient flow 规范链是三项需要分别记录的输入。

C24P29 的扩展脚本显示，早期 `n250` 对应 \(50+100+250=400\) 模。补算源列 `400:650` 后，将直接求解的相应块与已有子块拼接，并用 \(\gamma_5\) 厄米关系填充另一方向的交叉块。反向 perambulator 的时间端点、spin 及 mode 轴要一起交换，\(\mathcal T(t_1,t_2)=\gamma_5\mathcal T(t_2,t_1)^\dagger\gamma_5\)。这是读回与续算的约束。对三个 ensemble 的 `conf=10000`、\(t_s=0,1\) 抽查低模及低模–noise 小块，跨时间反向关系的相对 \(L_2\) 差不超过 \(7.1\times10^{-8}\)。C24P29 抽查的新增 noise–低模交叉块逐项一致。该检查覆盖所取小块和轴约定。

源码入口见 [C24P29 拼接及保存](/public/home/sush/EasyDistillation/work/perambulator.beta6.20_mu-0.2770_ms-0.2400_L24x72.py:381)、[E32P29 light 生成](/public/home/sush/EasyDistillation/work/perambulator.beta6.308_mu-0.2510_ms-0.2170_u00.859727_u0s0.954467_L32x64.py:97)、[F32P30 light 生成](/public/home/sush/EasyDistillation/work/perambulator.3.py:95)、[通用求逆与汇端投影](/public/home/sush/EasyDistillation/lattice/generator/perambulator.py:151)。

## 4. 在四维 Gradient Flow 中复用 Perambulator

四维流施加在 \(C_3\) 的非局域插入两端以及中间 Wilson line。2026-12-02 记录的 Blending B 生产从 thin links 演化规范场，使用同一流轨迹驱动费米子热流核 \(K(t_f)\) 并构造插入的空间直线。核子源/汇、旁观夸克线和 \(C_2\) 使用普通未流基底与 perambulator。

1. **流动基底。**把原始时间片 \(\sigma\) 的 Blending 列 \(V_{\sigma n}\) 嵌入完整四维格点，初值只在该时间片有支撑。积分四维协变热方程，按 fermion APBC 处理时间边界，保存所需 \(t_J\) 的响应 \(\Phi_{\sigma n}(t_J)=[K(t_f)V_{\sigma n}](t_J)\)。当前缓存按 \(\sigma,t_J,t_f\) 区分，并用四维传播后的丢弃范数检查有限时间窗。正流时热核混合原始时间片，流后向量通常不再正交，构造端点响应时保留其原振幅。
2. **广义顶角。**在插入时间 \(t_J\)，以同一流化规范场构造 \(W_{t_f}(z;t_J)\)，计算
   $$
   J_{mn}(t_J;\sigma_a,\sigma_b,z)
      =\langle\Phi_{\sigma_a m}(t_J),\,W_{t_f}(z;t_J)\Phi_{\sigma_b n}(t_J)\rangle .
   $$
   内积包含 Wilson line 末端的空间位移。源时间标签 \(\sigma_a,\sigma_b\) 分别标识左、右边的原始基底，二者都要求和。
3. **按生产 B 方案加权一次。**基底文件保存未乘联合权重的四维响应。对 \(\sigma_a=\sigma_b\bmod N_t\) 的顶角块，用该组的二指标表 \(\omega^{(2)}\)。对不同原始时间片，用 \(w_m w_n\)，其中各扇区 \(w=d/n\)，按当前实际保留数量取 \(n\)。同时间同扇区有 \(m=n\) 的 \(d/n\)，以及 \(m\ne n\) 的 \(d(d-1)/[n(n-1)]\)。不同扇区使用一阶权重乘积。这是基于原始抽样结构的生产估计处方。跨时间因子化依赖抽样独立性，核子多线的完整高阶联合矩仍需要单独验证。
4. **接回普通传播子。**从源、汇时间对应的 perambulator 文件读出终止在 \(\sigma_b,\sigma_a\) 的矩形块，2026-12-02 记录的模式范围为插入端 650/400 与源汇端 150/200。对汇侧块用 `seq_peram` 按 \(\gamma_5\) 厄米关系重排。活动线的连接示意为
   $$
   \sum_{\sigma_a,\sigma_b}\sum_{m,n}
   \mathcal T_f(t_{\rm snk},\sigma_a)_{\cdots m}
   \Gamma\,\widetilde J_{mn}(t_J;\sigma_a,\sigma_b,z)
   \mathcal T_f(\sigma_b,t_{\rm src})_{n\cdots},
   \qquad \widetilde J=\Omega\odot J.
   $$
   再与旁观传播子、自旋投影和源汇 VVV 做 Wick 收缩。代码先收缩 \(\sigma_a\) 及其中一个插入 mode，给不同 Wick 项复用中间量，之后累加 \(\sigma_b\)。

这里使用了 \(V^\dagger K^\dagger O K V=(KV)^\dagger O(KV)\)。只要普通 perambulator 覆盖所需的时间、基底和 flavor，每个新流时间只需重新生成或读取 \(K V\)、流化 Wilson line 和顶角，普通 \(D_f^{-1}\) 块可以复用。改变基底实现时须保持 perambulator 两端使用同一组态、时间片和随机基底列。历史 A 方案使用统一二指标权重，该批 B 产物通过 `weight_scheme=same_time_second_cross_time_independent_product` 和 `weight_applied_count=1` 区分。

实现见 [F32P30 四维基底](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x96_B_rf025_front50_20261127/generate_basis.py:63)、[B 权重](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x96_B_rf025_front50_20261127/reference/flow_common_l32x96.py:449)、[perambulator 读入与收缩](/public/group/lqcd/donghx/Gradient_Flow_GluonPDF/quark_l32x96_B_rf025_front50_20261127/gpu_worker.py:97)。流方程和权重的详细推导见 [flow_equation.md](/public/home/donghx/.codex/Markdown/flow_equation.md:94) 和 [basis_vertex.md](/public/home/donghx/.codex/Markdown/basis_vertex.md:438)。

## 5. C24P29 与 F32P30 的 BI 异常向量修正

### 5.1 修正依据与适用输入

2026-12-14 阅读 `lqcddb_update/physics.md` 后，确认其中要求在 C24P29、F32P30 每个时间片的中间 BI 区域，剔除每个 10 向量子块的第一个向量。原 BI 区域含 5 个大组，每个大组有两个子块，共剔除 10 个向量，保留 90 个 BI 向量。精确区和所选 noise 区的原始索引参与配套的有序筛选。[修正规则来源](/public/home/sush/distillation/lqcddb_update/physics.md:79)

本节中的有效维数为修正目标。核对到的 HYP connected 代码在生成权重时使用 `N_sum=[20]*5`、`N_extract=[10]*5`，C24P29 的 `noise=500`，F32P30 的 `noise=200`。下面的 source/sink 维数对应这些脚本的默认参数，具体批次按其 `NEV_SRC`、`NEV_VVV` 和实际 noise 选择确定。[C24P29 调用](/public/group/lqcd/donghx/Strange_PDF/Conneted_Diagram_final/Calc_L24x72_new3.py:1723) [F32P30 调用](/public/group/lqcd/donghx/Strange_PDF/Conneted_Diagram_final/L32x96/Calc_L32x96.py:2040)

### 5.2 原始索引、有效维数与 noise 位置

下表的剔除索引全部采用原始文件中的零起始编号。

| Ensemble | 精确向量数 | 剔除的原始索引 | 筛选后 BI 向量数 |
|---|---:|---|---:|
| C24P29 | 50 | `50,60,70,80,90,100,110,120,130,140` | 90 |
| F32P30 | 100 | `100,110,120,130,140,150,160,170,180,190` | 90 |

记实际使用的 noise 数量为 $N_{\mathrm{noise}}$，筛选后的有效维数为

$$
N_{\mathrm{eff}}
=
N_{\mathrm{exact}}+90+N_{\mathrm{noise}}.
$$

| 使用方案 | 原始选择范围 | 筛选后有效维数 | noise 原始起点 | noise 筛选后起点 |
|---|---|---:|---:|---:|
| C24P29，500 个 noise | `[0:650]` | $50+90+500=640$ | 150 | 140 |
| F32P30，200 个 noise | `[0:400]` | $100+90+200=390$ | 200 | 190 |
| F32P30，400 个 noise | `[0:600]` | $100+90+400=590$ | 200 | 190 |

F32P30 的 590 维方案以覆盖原始 600 个 mode 指标的配套 perambulator 为前提。第 1 节核验的普通 perambulator 覆盖原始前 400 个 mode，适用 200 个 noise、筛选后 390 维的方案。读取时使用原始文件名及标签定位输入，通过内存中的索引表建立有效基底，并在新结果元数据中记录筛选索引和有效维数。[文件选择与维数说明](/public/home/sush/distillation/lqcddb_update/physics.md:83)

### 5.3 Eigenvector 与 perambulator 的同步筛选

设 $I_t(a)$ 是时间片 $t$ 上第 $a$ 个保留向量在原始文件中的索引，则

$$
V'_t(x,a)=V_t\bigl(x,I_t(a)\bigr).
$$

对定义为源、汇基底投影的 perambulator，筛选关系为

$$
\tau'_{\alpha a,\beta b}(t,t')
=
\tau_{\alpha I_t(a),\,\beta I_{t'}(b)}(t,t').
$$

这里 $\alpha,\beta$ 是自旋指标。两个 mode 轴各自使用对应端点、对应子空间的有序索引表。current 子空间及重子 source/sink 子空间分别由其原始范围筛选得到。按已核对脚本的默认设置，对应的目标维数为

| Ensemble | current 原始 / 筛选后维数 | source/sink 原始 / 筛选后维数 | current–source 矩形块的目标末两轴 |
|---|---|---|---|
| C24P29 | $650\to640$ | $150\to140$ | `(640,140)` |
| F32P30 | $400\to390$ | $200\to190$ | `(390,190)` |

例如 F32P30 可用以下索引构造筛选后的 current–source 块。`peram_raw` 的轴定义采用第 1 节给出的存储格式。

~~~python
import numpy as np

original_current_count = 400
original_source_count = 200
excluded = np.arange(100, 200, 10)
current_indices = np.setdiff1d(
    np.arange(original_current_count), excluded, assume_unique=True
)
source_indices = current_indices[current_indices < original_source_count]

eigen_current = np.take(eigen_raw, current_indices, axis=0)
eigen_source = np.take(eigen_raw, source_indices, axis=0)
peram_current_source = np.take(peram_raw, current_indices, axis=-2)
peram_current_source = np.take(peram_current_source, source_indices, axis=-1)

assert len(current_indices) == 390
assert len(source_indices) == 190
~~~

源汇间的旁观传播子使用 source/sink 两端对应的索引表。反向传播子的时间端点、spin 和 mode 轴按第 3 节的 $\gamma_5$ 厄米关系处理。筛选后的源汇 $VVV$、插入顶角及活动线传播子共同使用相应的有效指标空间。[默认 C24P29 源汇维数](/public/group/lqcd/donghx/Strange_PDF/Conneted_Diagram_final/Calc_L24x72_new3.py:1506) [默认 F32P30 源汇维数](/public/group/lqcd/donghx/Strange_PDF/Conneted_Diagram_final/L32x96/Calc_L32x96.py:1763)

### 5.4 重新生成 $\Omega$ 权重

$\Omega$ 补偿 blending 各子空间的抽样数量，并处理同一时间片上多个指标的联合抽样关系。修正后采用

~~~python
N_sum = [18] * 5
N_extract = [9] * 5
~~~

每个大组包含 $18/9=2$ 个子块。各子块代表的原始谱空间维数为

$$
D_\ell=\frac{N_{\mathrm{eigen},\ell}}{2}.
$$

对应的原始谱块参数为

| Ensemble | `N_eigen` | 每个大组内两个子块各自的 $D_\ell$ |
|---|---|---|
| C24P29 | `[100,200,300,500,800]` | $50,100,150,250,400$ |
| F32P30 | `[100,200,400,600,800]` | $50,100,200,300,400$ |

单个子块保留 9 个向量，对 $r$ 个互不相同的指标，联合权重为

$$
w_r(D)
=
\prod_{j=0}^{r-1}\frac{D-j}{9-j}
=
\frac{(D)_r}{(9)_r},
\qquad
(D)_r=D(D-1)\cdots(D-r+1).
$$

单指标权重为

$$
w_1(D)=\frac{D}{9}.
$$

二维权重中，同一子块的对角与非对角项分别为

$$
\Omega_{ij}
=
\begin{cases}
\dfrac{D}{9}, & i=j,\\[6pt]
\dfrac{D(D-1)}{9\times8}, & i\ne j.
\end{cases}
$$

不同子块的指标使用各自一阶权重的乘积。精确区的一阶权重为 1。Noise 区按实际选用的 $N_{\mathrm{noise}}$ 及原始高模补空间维数生成权重。后者由原始谱划分决定，

$$
D_{\mathrm{noise}}
=
3N_L^3-N_{\mathrm{exact}}-\sum_{\ell=1}^{5}N_{\mathrm{eigen},\ell}.
$$

因此 C24P29、F32P30 分别使用

$$
D_{\mathrm{noise}}^{\mathrm{C24P29}}=39522,
\qquad
D_{\mathrm{noise}}^{\mathrm{F32P30}}=96104.
$$

按子块与指标相等关系重建完整 $\Omega$ 后，将权重施加到相应顶角一次。HYP PDF 空间非局域插入的左右端点位于同一时间片，调用示例如下。

~~~python
# C24P29, 500 noise vectors
omega_c24 = fun_eigen.create_omega_accelerate(
    exact=50,
    N_eigen=[100, 200, 300, 500, 800],
    N_sum=[18] * 5,
    N_extract=[9] * 5,
    noise=500,
    conserved=False,
    normal=False,
    dim=2,
)

# F32P30, 200 noise vectors
omega_f32 = fun_eigen.create_omega_accelerate(
    exact=100,
    N_eigen=[100, 200, 400, 600, 800],
    N_sum=[18] * 5,
    N_extract=[9] * 5,
    noise=200,
    conserved=False,
    normal=False,
    dim=2,
)
~~~

两者的二维 $\Omega$ 目标形状分别为 `(640,640)`、`(390,390)`。这里的参数调用展示筛选后基底对应的权重方案。API 参数含义及同指标联合权重的处理见 [create_omega_accelerate](/public/home/sush/distillation/lqcddb_update/src/lqcddb/eigvectors/vertex.py:127)。

### 5.5 时间标签与四维 Gradient Flow 的衔接

连接相邻时间片的守恒流按两个时间片各自的抽样独立加权。这里用于区分联合权重的时间标签属于原始抽样基底。[相邻时间片权重规则](/public/home/sush/distillation/lqcddb_update/physics.md:90)

对第 4 节的四维流化顶角，时间标签采用原始基底时间片 $\sigma_a,\sigma_b$。筛选后流动基底写为

$$
\Phi'_{\sigma a}(t_J)
=
\bigl[K(t_f)V_{\sigma,I_\sigma(a)}\bigr](t_J).
$$

在 B 方案的时间结构下，使用筛选后重新生成的权重，

$$
\Omega_{mn}(\sigma_a,\sigma_b)
=
\begin{cases}
\omega_{mn}^{(2)},
& \sigma_a=\sigma_b\pmod{N_t},\\[4pt]
w_mw_n,
& \sigma_a\ne\sigma_b\pmod{N_t}.
\end{cases}
$$

跨时间片因子化采用第 4 节记录的抽样独立性假设。同时间片的对角、非对角指标按第 5.4 节的抽样规则处理。流化基底缓存的 mode 顺序、广义顶角及普通 perambulator 通过原始索引表配对。

### 5.6 HYP quark PDF 的后续更新流程

1. 按组态、时间片和所用子空间生成有序筛选索引，记录原始文件标签、剔除索引、实际 noise 数和有效维数。
2. 将筛选作用到 current、source/sink 的 eigenvector，以及每个配套 perambulator 的相应 mode 轴，并重建源汇 $VVV$ 和空间非局域插入顶角。
3. 用 `N_sum=[18]*5`、`N_extract=[9]*5` 及各 ensemble 的谱块参数、实际 noise 数重新生成并施加 $\Omega$。
4. 对使用这些 BI 模式的 $C_2$、connected $C_3$、disconnected loop 按修正后的子空间与权重重新收缩。Connected 和 disconnected 的比较使用匹配的源汇定义及 bootstrap 组态抽样。
5. 基于新关联函数更新 $C_3/C_2$、self ratio、adjacent self ratio、裸矩阵元和零动量重整化输入，再更新 hybrid renormalization、$\lambda$ 外推、Fourier 变换及 lightcone matching。

上述影响范围依据异常 BI 模式实际进入的收缩轴确定。源汇子空间由筛选后的基底定义时，平台与激发态参数从对应的新关联函数重新提取。

### 5.7 本次权重构造核对

采用 `lqcddb_update/src/lqcddb/eigvectors/vertex.py` 中 `create_omega_accelerate` 的 NumPy 实现，按第 5.4 节参数生成 C24P29 和 F32P30 的二维权重，实际得到 `(640,640)` 和 `(390,390)`。检查通过的项目包括全部元素的有限性、精确区权重、同一 BI 子块的对角和非对角权重、不同子块的一阶权重乘积，以及 noise 区对角权重。有效索引计数与第 5.2、5.3 节的目标维数一致。
