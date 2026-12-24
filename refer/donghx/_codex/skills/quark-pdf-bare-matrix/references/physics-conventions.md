# 算符、方向与观测量

## 当前 HYP3D5 投影

生产代码 `Fit_SKILL/C3_Ratio_Bootstrap/c3ratio/conventions.py` 保存 DeGrand–Rossi gamma 矩阵。令 \(k\) 为动量和 Wilson line 的空间轴，\(j\perp k\) 为横向轴。零动量仍依算符方向选 \(k\)。

| channel | 电流收缩 | 核子极化子 | ratio 层整体相位 |
|---|---|---|---|
| unpolarized | \(\gamma_4\) | `nopol` | \(+1\) |
| helicity | \(\gamma_5\gamma_k\) | 对应纵向 | \(-i\) |
| transversity | \(\gamma_4\gamma_j\gamma_5\) | 对应横向 | \(+i\) |

Tensor 的两个横向分量先分别保存，再读 `transversity_component_factors` 后平均。当前配置两个权重符号均为 \(+1\)，状态 `pending_external_physics_confirmation`。与文献 \(\sigma_{kj}\) 或旧 `sigij` 对照时，逐项核对 Euclidean \(\sigma_{\mu\nu}\) 定义、指标顺序、横向极化子和整体相位。gamma 代数单测与方向同号性各自只能检查内部一致性。外部算符相对符号核实后才更新生产约定。更换 vector 的 \(\gamma_4\) 为沿线 \(\gamma_k\) 需要按新算符生产/投影和归一化，保留对应核及混合检查的来源。

`u`、`d` 是 connected Wick 收缩。对 \(u-d\) 在同配置、同方向、同位移分支上先相减 \(C_3\)，然后构造 ratio/self ratio。单个 flavor 的幅度为其 connected 贡献，\(u-d\) 的断开项抵消依赖简并 light quark 的同位旋对称假设。裸量依赖格距、动量、Wilson-line 处方和算符。

## 方向、位移与排序

同一 bootstrap 内，先对各方向的源平均 \(C_3\)、\(C_2^{\rm nopol}\) 分别作配置平均，形成 \(R_d^\pm=\overline{C_{3,d}^\pm}/\overline{C_{2,d}^{\rm nopol}}\)。\(d\) 标方向，\(\pm\) 表示 `plus_dz` 与 `minus_dz`。本地约定 \(R_{\rm even}=(R^++R^-)/2\)、\(R_{\rm odd}=(R^--R^+)/2\)。非零动量方向顺序 \(+z,+y,+x,-z,-y,-x\)，负动量的 odd 乘 \(-1\) 后与正向一起平均。\(P=0\) 用三个正向。拟合的复输入为偶实部加 \(i\) 乘奇虚部。\(z=0\) 的 odd 是对称零；在已核验无 odd 信号的 \(P=0\) 支路只拟合实部。

用 `direction-check` 比较对齐后的方向。对零信号与浮点零使用数值容差，报告低信噪、缺方向和质量门失败。比较不同处理顺序时，同一动量的两个 ratio 先用相同方向集、组态和权重构造，再计算配对差。方向级的统计波动会影响分母，估计量改变时要单独比较窗稳定性与异常分母。

## 两种直接 self ratio

逐方向用 \(C_3(z)/C_3(0)\) 后投影平均，是三点函数归一化方案。实现中以局域两条位移分支的平均作为各方向共同分母。若先获得平均的复数 \(R_n\)，再构造 \(R_n/\operatorname{Re}R_0\)，使用的是 projected-ratio self ratio。单方向、同一 \(T,\tau\) 且共用 \(C_2\) 时 \(C_2\) 可代数约去。跨方向做完非线性运算后，两种平均顺序一般给出不同估计量，需显式标识。两种 self ratio 都应分别检查分母；\(S_0=1\) 是归一化定义。绝对幅度需由同 replica 的独立 \(R_0\) 拟合恢复。[本地推导与对照](/public/home/donghx/.codex/Markdown/self_ratio.md) · [arXiv:2610.39944v1](https://arxiv.org/abs/2610.39944v1)
