# 功能: 计算带动量的 2pt_NP, 插入算符为 Cg5gt = gamma(7) @ gamma(4).
# 说明: 输出文件名中的动量是体系总动量, 等于两个核子动量之和, 即 2 * p_nucl.
#      CPU 后端用 MPI 并行, 8 个 rank 各算一段连续时间片; GPU 后端单进程.
# 输入: conf_short, conf_id, dir, mom, backend(numpy 或 cupy).
# 输出: 带动量的 2pt_NP; 各 rank 的阶段信息写入同一作业日志.


import importlib
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

from contract_str import NP_coeff, NP_indexes


# ---- 从上级目录 98_tools 导入通用函数 ----
sys.path.append(str("/public/home/huangcl/06_deuteron_gluon_pdf/98_tools"))
from output_tools import save_npy  # noqa: E402  # type: ignore
from profiling_tools import print_mem_peak  # noqa: E402  # type: ignore
from distillation_tools import calc_vvv, read_peram_timeslice  # noqa: E402  # type: ignore
from snsc_params import get_conf  # noqa: E402  # type: ignore
from gamma_matrix import gamma  # noqa: E402  # type: ignore

# ==================== 内部参数 ====================
# 计算收缩使用的库: "pyqcd" 表示 pyqcd.einsum, "opt_einsum" 表示 opt_einsum.
einback = "opt_einsum"

# ==================== 初始化 ====================
conf_short = sys.argv[1]
conf_id = int(sys.argv[2])
dir = sys.argv[3]
mom = int(sys.argv[4])

# CPU 的多进程由 bash 的 mpirun 提供, GPU 只运行单个进程.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# xp 由 bash 输入: "cupy" 表示 CuPy(GPU), "numpy" 表示 NumPy(CPU).
if sys.argv[5] == "cupy":
    import cupy as xp
else:
    import numpy as xp

# 按 einback 选择 contraction 的库模块.
if einback == "pyqcd":
    einback = importlib.import_module("pyqcd.einsum")
else:
    einback = importlib.import_module("opt_einsum")

conf = get_conf(conf_short)
Nt = conf["Nt"]
Nx = conf["Nx"]
N_dt = 24

p_nucl = [0, 0, 0]
smear_momentum = [-3, 0, 0]  # [px, py, pz] = [-3, 0, 0]

conf_name = conf["conf_name"]
peram_dir = (
    f"/public/home/sunp/sunpeng_new_disk/mom_smear_perambulators/"
    f"{conf_name}/output_dir_data/mz0_my0_mx-3/{conf_id}"
)
eigvec_dir = f"/public/group/lqcd/eigensystem/{conf_name}/{conf_id}"
result_dir = f"{Path(__file__).resolve().parent}/test/{conf_short}/{conf_id}"

# ==================== 结果文件检查 ====================
# 文件名中的动量为体系总动量, 等于两个核子动量之和.
result_file = (
    f"{result_dir}/NPcorr_Px{2 * p_nucl[0]}Py{2 * p_nucl[1]}"
    f"Pz{2 * p_nucl[2]}_mx{smear_momentum[0]}my{smear_momentum[1]}"
    f"mz{smear_momentum[2]}_conf{conf_id}.npy"
)

# 结果文件已存在说明该组态已算完, 仍按正常结束输出 "job done" 后退出.
# 组态检查文件能识别为 done, 连续编号批量重提交时能快速跳过已完成的组态.
# 各 rank 的路径相同, 由 rank 0 判断后广播, 保证所有 rank 同时退出.
file_exists = comm.bcast(Path(result_file).exists(), root=0)
if file_exists:
    comm.Barrier()
    if rank == 0:
        print(f"job done, file exists: {result_file}", flush=True)
    sys.exit(0)

# ==================== 开始计算 ====================
st_total = time.perf_counter()
print(f"einback: {einback.__name__}, xp: {xp.__name__}")
use_gpu = (xp.__name__ == "cupy")

# 每个 rank 的时间片必须等长, 否则 Allgatherv 拼接和余数时间片都会出错.
if Nt % size != 0:
    raise ValueError(f"Nt={Nt} is not divisible by size={size}")

# 本 rank 负责的连续绝对时间片 [t_start, t_end), VVV 和 t_src 共用该区间.
# GPU 单进程时 size=1, 即覆盖全部时间片.
t_chunk = Nt // size
t_start = rank * t_chunk
t_end = t_start + t_chunk
print(f"rank {rank}/{size}: t interval=[{t_start}, {t_end})", flush=True)

# ========== 计算 vvv ==========
st_vvv = time.perf_counter()

# para: t_local, eig1_idx, eig2_idx, eig3_idx
vvv_local = calc_vvv(
    eigvec_dir,
    conf_id,
    Nt,
    Nx,
    p_nucl,
    smear_momentum=smear_momentum,
    t=(t_start, t_end),
    xp=xp,
    einback=einback,
)

# 获取本征矢数目.
Nev = vvv_local.shape[1]
if use_gpu:
    xp.get_default_memory_pool().free_all_blocks()
print(f"element p_nucl={p_nucl} momsmear={smear_momentum} calc done")
print(f"rank {rank}/{size}: vvv done, time={time.perf_counter() - st_vvv:.0f}s",
      flush=True)
print_mem_peak(f"rank{rank}_after_vvv", use_gpu=use_gpu)

# ========== 合并 vvv ==========
# GPU 单进程直接使用本地 vvv; CPU 用 Allgatherv 按 rank 顺序拼成完整时间序列.
if use_gpu:
    # para: t, eig1_idx, eig2_idx, eig3_idx
    vvv = vvv_local
else:
    # 各 rank 时间片等长, mpi4py 按 rank 顺序写入完整数组, 不需要展平或偏移.
    # para: t, eig1_idx, eig2_idx, eig3_idx
    vvv_host = np.empty((Nt, Nev, Nev, Nev), dtype=np.complex128)
    comm.Allgatherv(
        np.ascontiguousarray(vvv_local),
        [vvv_host, vvv_local.size],
    )
    vvv = xp.asarray(vvv_host)


# ========== 收缩路径优化 ==========
# 采用 DP 表象计算
Cg5gt = xp.asarray(gamma(8, "DP"))

# $O=u^T\Gamma d$ -> $O^\dagger=\bar{d}(g4\Gamma g4^T)\bar{u}^T$,
g4 = xp.asarray(gamma(4, "DP"))
Cg5gt_bar = g4 @ Cg5gt.conj().T @ g4.T

vvv_shape = (Nev, Nev, Nev)

# DP 基下, 正宇称分量是旋量矩阵的前 2 个分量
# 结果只保留 r,q,z,y 的 0,1 分量, 这 4 个自旋指标所在轴截为 2, 减小计算量.
nucl_spin = "rqzy"
st_path = time.perf_counter()
contractions = []
for index, coeff in zip(NP_indexes, NP_coeff):
    peram_shapes = []
    peram_slices = []
    for block in index.split(","):
        cut_spin_sink = block[0] in nucl_spin
        cut_spin_source = block[1] in nucl_spin
        peram_shapes.append(
            (2 if cut_spin_sink else 4, 2 if cut_spin_source else 4, Nev, Nev)
        )
        peram_slices.append(
            (
                slice(0, 2) if cut_spin_sink else slice(None),
                slice(0, 2) if cut_spin_source else slice(None),
            )
        )

    # 指标按 peram, gamma 矩阵, vvv 三类分组, 组内顺序为 snk1, snk2, src2, src1.
    expression = einback.contract_expression(
        index + ",np,vx,wu,om,bdf,hjl,gik,ace->rqzy",
        *peram_shapes,
        Cg5gt,      # snk1,  第 6 个参数
        Cg5gt,      # snk2,  第 7 个参数
        Cg5gt_bar,  # src2,  第 8 个参数
        Cg5gt_bar,  # src1,  第 9 个参数
        vvv_shape,  # vvv_snk1
        vvv_shape,  # vvv_snk2
        vvv_shape,  # vvv_src2
        vvv_shape,  # vvv_src1
        constants=(6, 7, 8, 9),
        optimize="dp",
    )
    contractions.append((coeff, expression, peram_slices))
print(f"rank {rank}/{size}: path compile done, time={time.perf_counter() - st_path:.0f}s "
      f"expressions={len(contractions)}", flush=True)


# ========== 计算收缩 ==========
# DP 基下, 正宇称分量是旋量矩阵的前 2 个分量
# para: dt, t_source_local, spin, spin, spin, spin
corr_local = xp.zeros(
    (Nt, t_end - t_start, 2, 2, 2, 2),
    dtype=xp.complex128,
)

# para: r, q, z, y, 只保留 0,1 分量
tmpNP = xp.empty((2, 2, 2, 2), dtype=xp.complex128)

for t_src in range(t_start, t_end):
    st_src = time.perf_counter()
    peram = read_peram_timeslice(
        peram_dir,
        conf_id,
        t_src,
        Nt,
        N_dt,
        representation="DP",
        xp=xp,
        einback=einback,
    )

    for dt in range(N_dt):
        t_snk = (t_src + dt) % Nt
        vvv_variables = (
            vvv[t_snk],            # vvv_snk1
            vvv[t_snk],            # vvv_snk2
            xp.conj(vvv[t_src]),   # vvv_src2
            xp.conj(vvv[t_src]),   # vvv_src1
        )
        tmpNP.fill(0)
        for coeff, expression, peram_slices in contractions:
            variables = tuple(
                peram[dt][slice_sink, slice_source]
                for slice_sink, slice_source in peram_slices
            ) + vvv_variables
            tmpNP += coeff * expression(*variables, backend=xp.__name__)

        corr_local[dt, t_src - t_start] += tmpNP

    print(
        f"rank {rank}/{size}: t_src {t_src} done, "
        f"time={time.perf_counter() - st_src:.0f}s",
        flush=True,
    )
    print_mem_peak(f"rank{rank}_tsrc{t_src}_end", use_gpu=use_gpu)

# ========== 汇总结果 ==========
if use_gpu:
    # GPU 单进程直接使用本地结果, 不调用 MPI 汇总.
    # para: dt, t_source, spin, spin, spin, spin
    corr_NP = np.ascontiguousarray(xp.asnumpy(corr_local))
else:
    # CPU 按本 rank 的绝对时间片区间汇总到 rank 0.
    local_corr_host = np.ascontiguousarray(np.asarray(corr_local))
    corr_parts = comm.gather(
        (t_start, t_end, local_corr_host),
        root=0,
    )

    if rank == 0:
        # para: dt, t_source, spin, spin, spin, spin
        corr_NP = np.zeros((Nt, Nt, 2, 2, 2, 2), dtype=np.complex128)
        for part_start, part_end, corr_part in corr_parts:
            corr_NP[:, part_start:part_end] = corr_part

# ========== 保存 ==========
if rank == 0:
    save_npy(result_file, corr_NP, name="corr_NP")
    # 结果文件设为只读, 防止数据误覆盖.
    Path(result_file).chmod(0o444)

# 保证 "job done" 是最后一条输出
comm.Barrier()
if rank == 0:
    print(f"job done, time={time.perf_counter() - st_total:.0f}s")
