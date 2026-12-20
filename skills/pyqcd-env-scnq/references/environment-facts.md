# SC 集群环境指纹（2026-12-14 实测）

本文件只记录**与 PyQCD 运行相关**的事实；模块系统、DTK 安装、UCX/MPI 与 PyQUDA
的完整背景见 `configure/lib/scnq-v20261214`。

## 1. 节点与分区

| 项 | 值 | 采集命令 |
|---|---|---|
| 登录节点 | `login02`，Hygon C86 7185 32-core × 2（64 线程） | `nproc`、`/proc/cpuinfo` |
| 会话 CPU 亲和性 | 登录节点的交互 shell 可能被限到 **2 个 CPU**（`os.cpu_count()=64` 但 `len(os.sched_getaffinity(0))=2`） | `python -c "import os; print(len(os.sched_getaffinity(0)))"` |
| 内存 | 251 GiB（空闲 ~196 GiB） | `free -g` |
| DCU | 登录节点 **不可见**（`rocm-smi` 报 `No DRM devices available`） | `rocm-smi -i` |
| `kshctest` | 398 节点，`32` 核/节点，`126500` MB/节点 | `sinfo -p kshctest -o "%c %m %D"` |
| `kshdtest01` | 199 节点，gfx906 / Z100SM，每节点 4 DCU | `sinfo -p kshdtest01` |
| 上限 | `kshdtest01` 的 `--cpus-per-task` 实测 ≤ 8；DCU 必须显式 `--gres=dcu:N` | 见 SKILL §硬约束 7 |

## 2. 解释器与库

| 项 | base（`miniforge3`） | `venv-torch` |
|---|---|---|
| Python | 3.10.11 | 3.10.11（`include-system-site-packages = true`） |
| numpy | 2.2.6 | 1.26.4（DTK torch 2.1.0 与 numpy 2.x ABI 不兼容） |
| torch | 2.6.0+cu124（**DCU 不可用**） | 2.1.0 hip 5.7.24164（DCU 唯一可用） |
| BLAS | scipy-openblas 0.3.29，**USE64BITINT**（cblas 参数 64 位） | 同左（继承 base） |
| cupy | 导入失败（`libgalaxyhip.so.5: hip_4.3 not found`） | 同左 |
| h5py / scipy | 3.16.0 / 1.15.3（scipy 由本次任务补装，`pip install --no-deps scipy`） | 继承 base |
| opt_einsum | 3.4.0（本次任务补装，`pip install --no-deps opt_einsum`） | 继承 base |

**numpy 的 OpenBLAS 不能给 KUPL 用**：`USE64BITINT` 与标准 LP64 CBLAS 的 `int`
参数宽度不同。KUPL 需要 conda-forge 的 `libopenblas`（LP64）。

## 3. `venv-torch` 的运行期动态库序列

逐条 import 时的报错顺序（本次实测）：

1. `ImportError: libgfortran.so.4` → `torch/lib/libgfortran.so.4.0.0` 存在但缺
   `.so.4` 软链；
2. `OSError: libmpi.so.40` → 需要 `source ~/env.sh`（conda `lib` 进
   `LD_LIBRARY_PATH`）；
3. `ImportError: libssl.so.1.1` → 同上，`env.sh` 的 `OPENSSL11_PREFIX` 提供。

修好后的判据：

```bash
source ~/env.sh
export LD_LIBRARY_PATH=$HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
$HOME/quda-build/venv-torch/bin/python -c \
  "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
# 登录节点: 2.1.0 5.7.24164 False
# kshdtest01: 2.1.0 5.7.24164 True
```

## 4. 本次新增的本机改动（可回滚）

| 改动 | 位置 | 目的 |
|---|---|---|
| `libgfortran.so.4` → `libgfortran.so.4.0.0` 软链 | `$HOME/quda-build/venv-torch/.../torch/lib/` | 修 venv torch 导入 |
| `libopenblasp-r0.3.34.so` 复制 + `libopenblas.so{,.0}` 软链 | `$HOME/miniforge3/lib/` | 给 KUPL 提供 LP64 CBLAS |
| `opt_einsum 3.4.0`、`scipy 1.15.3` | base site-packages | 对照基准与测试套件依赖 |
| KUPL 构建产物 | `cpp/kupl/einsum/build/libpyqcdeinsum_kupl.so` | `native_available=True` |

回滚：删掉上表中的软链/文件即可；构建产物在 `.gitignore` 覆盖范围内，不入库。

## 5. 已知未验证项（2026-12-15 更新）

| 项 | 状态 |
|---|---|
| DCU 上 `pyqcd.einsum` 的 KUPL `dedicated` | **不可用**（KUPL 原生库只收 numpy 数组） |
| DCU 上 **CUDA 原生** `dedicated` | **可用**：`cpp/cuda/einsum/make-nv.sh` 用 DTK nvcc 构建 `libpyqcdeinsum_cuda.so`，`_kernel_cuda` 经 torch 桥接/`convert_to` 下发；实测 `cuda_dedicated`、混合精度 pack 期转换、分块 4 块均通过（2026-12-15） |
| DCU 上 cupy 后端 | **不可用**（DTK 的 `libamdhip64` 无 `hip_4.3` 符号） |
| `cuda_topology` 在 DCU | 原生归档已含 `topology_steps.h`、可构建；本次未专门基准 `cuda_topology`，`unverified` |

## 6. DCU 性能测量经验（2026-12-15 增补）

- **直接 ctypes 调 DTK `libcublas.so.12`**：必须先
  `ctypes.CDLL('libcudart.so', mode=ctypes.RTLD_GLOBAL)` 再加载 cublas，否则报
  `undefined symbol: cudaGetLastError`（DTK 25.04.2 的 cublas 依赖 libcudart）。
- **细长复数 GEMM 的 cuBLAS 形态**：DCU（gfx906）上 `complex64` 的
  `b=3,m=1600,n=100,k=10000` 用当前行主序 `C^T=B^T A^T`（cublas `OP_N,OP_N` 交换
  两侧）需 **9.35 ms**；改用 `OP_T,OP_T`（输出转置布局 `[B,N,M]`，再用一个 tile
  转置 kernel 回 `[B,M,N]`）只需 **6.16 ms**（`b=1` 时 3.27→2.10 ms）。
  `cpp/cuda/einsum/src/dedicated_apply.cu` 已把该路径写为自动启发式：
  `k>=1024 && batch*m*n<=2e6` 的复数步走 TT + 暂存转置。
- **探针方法**：用 `torch.bmm` 对拍可快速估计形状上限，但精确验证 cublas 选项需
  ctypes 直接调 `cublas{C,Z}gemmStridedBatched`（`data/tmp/dcu_cublas_probe.py`）。
  GPU 计时前后必须 `torch.cuda.synchronize()`；`bench_mixed --memory` 的子进程
  内存探针较慢（每个配置一次独立解释器加载）。
- **tune 档位**（2026-12-15 新内核）：`low` 第一、`mixed` 第二、`high` 第三、
  `original` 第四；`low`/`mixed` 有精度损失并标 `精度损失=是`、不更新
  `min_wall_ms`。DCU `distill6` 最终实测：`mixed` auto 3 块 **0.042 s vs
  opt_einsum 0.103 s = 2.43×**、峰值 **1039.7 MB vs 2404.2 MB = 0.433×**；
  `off` 2.38×（峰值 2098.4 MB = 0.873×）。
- **更多格点 QCD 方程套件**（2026-12-15 作业 131413726/131413729，缩尺结构验证，
  启用默认规划缓存）：`spin2_c2/spin2_c3/flowed_seq/basis_vertex/corr_overlap` 已并入
  `pyqcd/einsum/bench_mixed.py`；CPU mixed vs opt best：12.44×/3.36×/1.66×/
  2.48×(declined)/0.86×(declined)，DCU 3.43×/0.62×(小规模启动开销)/1.77×/
  0.96×(declined)/0.89×(declined)；较大缩尺 `spin2_c2_mid`(Ns48) CPU 6.03×、
  DCU 2.78×；`spin2_c3_large`(Ns100) CPU 4.63×、DCU 1.50×；`flowed_seq_large`
  CPU 1.79×、DCU 1.54×。同时修复 `_blocked_contract` 非输出固定标签分块只留最后
  一块的累加 bug（`spin2_c2`）。
- **DCU production 融合 c128→c64 首步 GEMM**（2026-12-15，作业 131417705/131419838/
  131420514，§13.19）：新导出符号 `qcd_cuda_fused_c128_gemm` 直接读 4.1 GB c128 `ekfl`
  一次、边读边窄化，`9×640000×400` kernel 7.11–7.16 ms（KTILE=16 为 14.79 ms，KTILE=8
  才打满带宽）；Python `_fused_gpu_first_step` 按 huge 操作数最外自由轴分块（production
  `e` 轴 4 块，每块 11 MiB）控制峰值。`bench_mixed --case production --backend torch`：
  `mixed:auto:greedy` **0.010 s vs opt best 0.024 s = 2.36×**，峰值 **3931.4 vs 7900.7 MB
  = 0.4976×（严格 ≤50%）**，全尺寸 rel **6.45e-7**（单块 0.009 s/2.75× 但显存 0.5003×）；
  `LAST_MIXED['fused_convert_gemm']` 记录 `split_label='e', chunks=4`。触发条件：GPU
  家族、complex128→complex64、唯一 ≥2^26 操作数、首步 `Out=free(A)+free(B)` 且缩并轴
  为两侧末尾连续轴、M≤16；否则回落原 cast 路径。CUDA 契约
  `test_fused_convert_gemm_on_cuda` 在 DCU 6/6 PASS。
- **GPU 小形状/declined 微调**（2026-12-15，§13.21）：① `_prefix_run` 把 torch/cupy
  首段中间体连续化（torch.einsum 外积返回 stride `(64,16,4,1,2)` 非连续，曾使
  dedicated 每调用失败回退 ~0.68 ms）→ DCU `spin2_c3` mixed 2.58→2.10 ms；
  ② declined 对 torch-CUDA/cupy 小输出纯归约（输出 ≤ 输入 25%，如 `corr_overlap`）
  改走 `kernel_force="backend"`（torch.einsum）：DCU 0.99 ms vs opt 2.03 ms = **2.05×**；
  `basis_vertex`（输出≈输入）保持 generic（opt 6.48 ms 附近）。
- **DCU declined 批处理色基融合核**（2026-12-15，§13.22）：新导出符号
  `qcd_cuda_batched_basis_c128` 计算 `C[N,batch,M]=A[batch,M,K]@B[N,batch,K]^T`
  （c128，M/K≤4；`zyxcd,nzyxd->nzyxc` 即 batch=4096,M=3,N=400,K=3），每线程先把
  A 的 3×3 色基小块载入寄存器，再循环 `kBasisRowsPerThread=8` 个 N 行（§13.25，
  A 的 load/指令流量降 8×）；`mixed._declined` 最先尝试，记账
  `declined_engine='cuda_fused_batch_c128'`。DCU 实测 `basis_vertex` mixed
  **0.555 ms vs opt best 6.535 ms = 11.78×**、rel 1.17e-16
  （rows=4 0.557 ms 持平；单行初版 1.09 ms/5.90×；原 generic 6.79 ms/0.96×）；`corr_overlap` 保持
  backend **1.97×** 附近。
  CUDA 契约 `test_batched_basis_contract_cuda`（kernel 直调 + `_fused` 接线）在 DCU PASS。
  反例（§13.24，作业 131440504）：同类小输出内积 `corr_overlap`（`nzyxc,mzyxc->nm`，
  64×64×3072 c128）改走直调 cuBLAS Zgemm 数值正确（rel 4.2e-16）但 DCU mixed
  1.009→2.122 ms（gfx906 小矩阵 Zgemm 慢于 torch.einsum 0.808 ms）；8×16 shared
  tile 朴素核（128 线程/32 blocks，每线程串行 K）1.001 ms；最终 **8×8 输出 tile +
  K_TILE=64 + 4 路 K 分组**（256 线程/block、64 blocks，real/imag 分离 shared
  stride65，块尾归并 4 部分和）成功：DCU corr_overlap **0.518 ms vs opt 2.002 ms =
  3.86×**、rel 2.76e-15（§13.29）。
- **GPU prefix 低精度引擎 + opt_einsum 表达式 + 分段规划器缓存**（2026-12-15 晚，
  §13.23，DCU 作业 131435974/131436541/131437590/131438475）：① GPU prefix 低精度段
  `resolve_low_kernel(auto)` 默认 generic，低精度段会触发分块（最大中间体 ≥64MiB 且
  ≥25% 输入，如 spin2_c2_mid 121.5MiB）时保留 dedicated（DCU 10.00 vs 分块 generic
  11.70 ms）；旧 ≥1M 元素阈值删除。② `_low_contract(engine="generic")` 在 GPU
  cast 后走缓存 `opt_einsum.contract_expression`（`_opt_expression_contract`，键
  方程/shapes/dtype/device/optimize，不持有张量），DCU spin2_c3 低精度段
  1.261→**0.848 ms**，`LAST_MIXED['low_engine_impl']` 记 `opt_expression`/`generic`。
  ③ `_best_stage_planner` 缓存进 `_STAGE_PLANNER_CACHE`（键方程/形状/itemsize），
  此前 `optimize='auto'` 每次重算 greedy/branch_2/dp 花 ~0.7 ms（spin2_c3 auto 3.08
  vs greedy 2.39），缓存后 auto 与 greedy 同速。
  DCU 终测（作业 131438475，rounds 3，mixed best vs opt best）：
  `spin2_c3` **1.655 ms vs 1.677 = 1.01×**（原 2.39 ms/0.71×）、`spin2_c2` **3.171 vs
  14.436 = 4.55×**、`flowed_seq` **1.125 vs 2.753 = 2.45×**、`spin2_c2_mid` **10.087
  vs 28.573 = 2.83×**（dedicated 分块）、`spin2_c3_large` **7.261 vs 12.140 = 1.67×**、
  `flowed_seq_large` **4.255 vs 7.176 = 1.69×**、`corr_overlap` **1.009 vs 1.999 =
  1.98×**、`basis_vertex` **1.095 vs 6.536 = 5.97×**；mixed 契约 DCU **18/18**。
- **prefix 纯转置阶段跳过**（2026-12-15，§13.27，作业 131448220）：`flowed_seq`/
  `flowed_seq_large` 的 prefix pick=[1] 第一段 `tambn->abmnt` 是单操作数纯转置；
  `_prefix_permutation_low_equation` 跳过双精度整块转置与 mid cast，把原操作数直接
  纳入低精度段（方程变回 `tSLnp,tambn->SLpamb`），记账 `first_permutation_skipped`/
  `low_eq`。DCU：`flowed_seq` 1.108→**1.012 ms = 2.72×**、`flowed_seq_large`
  4.252→**4.058 ms = 1.75×**；其余稳定（spin2_c3 1.01×、spin2_c2 4.65×、
  spin2_c2_mid 2.86×、spin2_c3_large 1.66×、corr_overlap 2.00×、basis_vertex 11.89×）。
- **tune=false 默认路由 `mixed + dp` + 首调警告**（2026-12-16，§13.31）：未指定
  `kernel_force`/无 `PYQCD_EINSUM_KERNEL_FORCE` 且 tune/profile 关闭时，默认
  `mixed + optimize=dp`（画像命中仍可覆盖）；每进程首次调用 `warnings.warn` 一次
  精度损失警告（~5e-7）并介绍 `low/mixed/high/original` 四内核优劣；`out=`/
  `specialize=False`/单算子/省略号/纯外积/形状特化/自定义 optimize 回落 generic。
  CLI 默认 `DEFAULT_KERNEL="mixed"`、报告 `optimize=dp`，自动容差档单精度化；
  mixed 契约 **19 项**（含 `test_default_route_mixed_dp_warns_once`）。
- **prefix generic 低精度段跳过 mid 连续化**（2026-12-15，§13.28，作业 131448782）：
  `_contiguous_chunk` 只在 `low_kernel=="dedicated"` 需要；generic 的缓存
  opt_einsum 表达式可直接吃非连续视图（torch cast 保留 stride）。DCU：`spin2_c3`
  mixed auto 1.653→**1.577 ms = 1.07×**、`spin2_c2` 3.108→**3.053 ms = 4.76×**、
  `flowed_seq` **1.008 ms = 2.74×**；mixed 契约 18/18。
- **CPU production 分块 cast + 并行 astype**（2026-12-15，作业 131424780，§13.20）：
  `_mixed._chunked_low_fallback` 对 numpy 巨大操作数按非输出自由轴分块
  （production `e` 轴 4 块、每块 c64 512 MiB，两路 `ThreadPoolExecutor` 并行
  `astype`——实测 8 核上 full astype 0.663 s、par2 0.385 s、par4 0.238 s/torch 0.236 s，
  但 par4 会占满 4 块=2 GiB；par2 峰值 1018 MB 仍 ≤50%），逐块低精度 generic 收缩求和。
  CPU production：`mixed:auto:dp` **0.659 s vs opt_einsum best(expression dp) 1.428 s
  = 2.17×**（greedy 0.685 s/2.08×），峰值 **1009.5/1018.3 vs 4009.3 MB =
  0.252/0.254×**（此前整份 cast 0.927 s/2047 MB=0.510×）；rel ~2.4e-7（chunk vs mixed）。
- **CPU production 分块 cast 3 路流水线**（2026-12-16，§13.33/§13.35，作业
  131476536/131477909）：
  `CHUNKED_LOW_WORKERS=3` 且每释放一块立即提交下一块 cast（最多 3 块低精度中间体
  同时存活）；kshctest 8 线程默认路由两次 **0.617/0.660 s vs opt expression
  1.493/1.433 s = 2.42×/2.17×**，峰值 **1475.6/3996.9 MiB = 0.369×**（批 3+1 为
  0.723 s/2.09×/0.370×；4 路峰值约 1.97 GiB 贴近 50% 上限，不取）。
  单块 prefix 顺序低精度收缩（c64 512 MiB）pyqcd generic dp 约 34 ms、opt 表达式
  约 32 ms，瓶颈是 astype 流量而非收缩计算。
- **新内核 DCU 实测**（作业 131402782，缩尺 distill6 nev=20，torch complex128）：
  `high` dtype=c128 rel=3.10e-15 `ran=high`；`low` dtype=c128 rel=1.72e-6
  `native_convert=True` `precision_loss=True` `ran=low`；`complex64` 上 `low`/`high`
  均为 c64 rel=1.70e-6（退化 dedicated）。

## 7. 从 PyPI 干净 venv 安装（2026-12-16，0.5.20 发布实测）

- 本机（CentOS 7 / glibc 2.17）新建 venv 后 `pip install --index-url https://pypi.org/simple
  "pyqcd==0.5.20"` 会在 **h5py 3.16** 上回落到源码构建并失败
  （`fatal error: H5Cpublic.h: No such file or directory`：3.16 只发
  manylinux_2_28 wheel，本机 glibc 2.17 不匹配）。先升级 pip，再显式钉
  `"h5py<3.13"`（3.12.1 提供 `cp310 manylinux_2_17` wheel）即可：
  `pip install --index-url https://pypi.org/simple "h5py<3.13" "pyqcd==0.5.20"`。
- 安装实测：源码轮子在 venv 内编译 KUPL 成功，`pyqcd.__file__` 位于
  `site-packages`；`python -m pyqcd --version` = `0.5.20`，`build_info()['backend']='kupl'`，
  `contract_path('ij,jk->ik')` opt_cost=48.0，`specializations()`=8638；首个未配置调用
  会按新默认 `mixed + optimize=dp` 打印一次精度损失警告（未设
  `PYQCD_EINSUM_AUTOTUNE=0` 时另起一轮 tune，测试脚本应设该环境变量避免几十秒 tune）。
- 发布门（`python -m pyqcd.testing.release_check --offline`）16/16：
  sdist/twine/native wheel KUPL 导出、双语文档示例与 Sphinx -W、docs 版本号 0.5.20 全通过。


## 8. DCU 生产默认 tune 实测（2026-12-21，§13.39）

- `refer/sush/runs/benchmark-production.py` 在 kshdtest01 上用 `--backend torch`
  跑 10 个真实生产场景（sush PJN 3pt/block/2pt/bubble + 用户 16 算子 + donghx flowed），
  生产默认 `PYQCD_EINSUM_PROFILE`/`PYQCD_EINSUM_AUTOTUNE` 开启；首次调用自动
  `k4o4` tune 并写 profile，首调含 tune（DCU complex128 317–534s/场景，主体为每组
  子进程启动/载入约 16–26s；budget=1000s 会截断超长场景）。原 `_xp_for_device("gpu")`
  在 torch 后端误走 cupy 导致 `UsageError`（exit 2），已修复为按 backend=torch 生成
  torch CUDA/HIP 张量并让 `_autotune` 兜住 SystemExit。实测原始 JSON/日志/summary 在
  `refer/sush/runs/`；DCU 默认 tuned 结果与 CPU 一样如实记录，含部分 <1×场景（k4o4
  将双精度 low/mixed 仅作参考不入 profile，且 opt_einsum 基线是预编译表达式）。
- **2026-12-21 修正（重要）**：上述旧 DCU tuned 结果受 tune 剪枝缺陷污染，不可作为
  真实 tune 矩阵。根因：子进程路线每组全新解释器首调有约 2.2–2.5 s 设备初始化开销，
  而旧 `_tune_worker` 在 warmup 期间也检查 `min_wall_ms`；首组 `high:greedy` 在初始
  15 s cutoff 下吸收冷启动后测到 53.3 ms 并把上界压低，后续所有组在 warmup 第一次
  调用就被 `Pruned`，从未测到稳态（旧日志 original 的 2526–4509 ms 是冷启动值）。
  修复：warmup 调用 `pruned=False`，只在 rounds 应用 `min_wall_ms`（进程内路线同）。
  验证作业 `132143382`（`e08r3n07`，DCU complex128 `sush_pjn3pt_u3_a`，输出
  `production-benchmark-dcu-complex128-verify-warmupfix-20261221.{json,log}`）：
  `high:branch_1/2/dp`=60.09/59.93/60.11 ms、`original:greedy/branch_1/branch_2/dp`=
  132.59/137.59/96.21/39.73 ms，profile winner=`original:dp`(39.73 ms)，稳态
  `pyqcd:default` min=41.32 ms（旧 54.09 ms），opt_einsum expression dp=29.69 ms
  （仍 0.72×，但差距已还原为 real per-call direct contract/规划开销而非冷启动）。
  旧 DCU 全量矩阵须在修复后重跑；新增回归契约
  `_einsum_tune_isolation_contract::test_subprocess_warmup_is_not_pruned_by_min_wall`。
- **完整修复后复测（2026-12-21 03:30）**：作业 132144768（CPU c128）、132144770
  （CPU c64）、132144774（DCU c128）、132144778（DCU c64），各 10/10 场景完成；
  输出 `production-benchmark-*-20261221-rerun.{json,log}`、对应 `-rerun-profiles/`、
  `production-benchmark-summary-20261221-rerun.md`。DCU c128 winner 由旧 `high:greedy`
  变为 `original:*`（A `original:dp` 39.654 ms，steady 40.422 ms vs opt 29.964 ms 0.74×；
  B-D 57.1–59.5 ms vs 50.5–51.0 ms 0.85–0.88×）；DCU c64 B-D 也变为 `original`
  （26.6–28.0 ms，0.83–0.87×），A 仍 `high:greedy` 24.106 ms（0.47×）；CPU c128
  bubble winner `high:dp` 7.259 ms（6.13×），CPU c64 mu `original:dp`。
