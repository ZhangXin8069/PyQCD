import argparse
import time
from pathlib import Path

import numpy as np
from lqcddb.base import (cached_contract, creat_mom_list, get_backend, set_backend,
                         get_mpi_data, get_mpi_tlist, getMPIRank, getMPISize, mpinit)
from lqcddb.constant import gamma
from lqcddb.contraction import seq_peram
from lqcddb.eigvectors import vertex_creator


def Readin_gauge(conf_file, lattice_size):
    
    backend = get_backend()
    Nz, Ny, Nx, Nt = lattice_size
    
    f = open("%s" % conf_file, "rb")
    gauge = backend.fromfile(f, dtype=">f8")
    gauge = backend.array(gauge)

    gauge = gauge.reshape(Nt, Nx, Nx, Nx, 4, 3, 3, 2)
    gauge = gauge[..., 0] + gauge[..., 1] * 1j
    f.close()

    return gauge

parser = argparse.ArgumentParser(description="Pion conserved current with the first vector of each BI subblock removed")
parser.add_argument("conf_id")
parser.add_argument("--compare", action="store_true", help="also contract the original 650-vector current")
args = parser.parse_args()
conf_id = args.conf_id

# 初始化numpy or cupy
set_backend('numpy')
backend = get_backend()

# 格子数据和 mpi 
lattice_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 12]
mpinit(grid_size = grid_size, latt_size = lattice_size, backend = backend.__name__)

rank = getMPIRank()
size = getMPISize()

Nx, Ny, Nz, Nt = lattice_size

t_sep = 8
Nev_src = 50
N_eigen = [100, 200, 300, 500, 800]
noise = 500
# 原文件每组有两个连续的 10 维子块。只去掉各子块首项，保留精确模和噪声。
block_size = 10
blocks_per_group = 2
noise_start = Nev_src + len(N_eigen) * blocks_per_group * block_size
Nev_full = noise_start + noise
excluded = np.arange(Nev_src, noise_start, block_size)
keep = np.delete(np.arange(Nev_full), excluded)
Nev_max = len(keep)

ensemble = 'beta6.20_mu-0.2770_ms-0.2400_L24x72'
tag = 'e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12.npy'
eigen_dir = Path('/nexdata/project/lqcd/sush/eigensystem') / ensemble / conf_id
peram_dir = Path('/nexdata/project/lqcd/sush/perambulators') / ensemble / 'light' / conf_id
if not peram_dir.is_dir():
    raise FileNotFoundError(peram_dir)
if rank == 0:
    print(f'conf={conf_id} tsep={t_sep} excluded={excluded.tolist()} Nev_curr={Nev_max} compare={args.compare}')

#读取规范场
if rank == 0:
    gauge_link = Readin_gauge(
        f'/public/home/sush/share_work/configurations/CLOVER/{ensemble}/{ensemble}_cfg_{conf_id}.stout_smear.1.0.125.lime.contents/msg02.rec04.ildg-binary-data',
        lattice_size = lattice_size
        )

    #将规范场的维度设置为(Nd, Nt, Nz, Ny, Nx, Nc, Nc)即link方向，时间，Z, Y, X, c, c
    gauge_link = gauge_link.transpose(4, 0, 1, 2, 3, 5, 6)
    
else:
    gauge_link = None

gauge_link = get_mpi_data(data = gauge_link, mdtype = 'TScatter', root = 0, axis = 1)

fun_eigen = vertex_creator(Nx = Nx)
# sink Mom
Mom_sink = creat_mom_list(Mom = [0, 0, 0], fix_Q2 = True) # P = [0, 0, 0]
phase_exp_2pt = backend.empty((len(Mom_sink), Nx, Nx, Nx, 3), dtype = complex) # e^{-ipx}

for i in range(len(Mom_sink)):
    phase_exp_2pt[i] = backend.asarray(fun_eigen.phase_exp_VdV(Mom = Mom_sink[i]))

t_rank, _, _ = get_mpi_tlist(Nt = Nt, t = range(Nt), gtype = 'TScatter')

sink_VdV = np.zeros((Nt//size, len(Mom_sink), Nev_src, Nev_src), dtype = complex)
# 两种方案共用相同的时间链接。对照模式先计算完整顶点，再选取两条腿的子矩阵。
selections = {Nev_max: keep}
if args.compare:
    selections[Nev_full] = slice(None)
eigen_indices = slice(None) if args.compare else keep
curr_VdV = {}
for nev in selections:
    curr_VdV[nev] = np.empty((len(t_rank), 2, nev, nev), dtype=complex)

st_eigen = time.perf_counter()
for local_t, t in enumerate(t_rank):
    eigvecs_min = backend.load(eigen_dir / f'{conf_id}_t{t:03d}_{tag}')[eigen_indices]
    eigvecs_max = backend.load(eigen_dir / f'{conf_id}_t{(t+1)%Nt:03d}_{tag}')[eigen_indices]
    sink_VdV[local_t] = fun_eigen.Mom_VdV_sink_t(phase_exp=phase_exp_2pt, eigvecs=eigvecs_min[:Nev_src])
    vertex = fun_eigen.VdV_sink_t_link(
        eigvecs=eigvecs_min, eigvecs_max=eigvecs_max, link_dir='T',
        phase_exp=phase_exp_2pt, gauge_link=gauge_link[:, local_t], conserved=True
    )
    if args.compare:
        curr_VdV[Nev_full][local_t] = vertex
        vertex = vertex[:, keep[:, None], keep]
    curr_VdV[Nev_max][local_t] = vertex

# 每个子块代表的空间维数不变，每组仍有两个子块。守恒流在 t 和 t+1 分别加权。
for nev in selections:
    retained = block_size if nev == Nev_full else block_size - 1
    curr_VdV[nev] *= fun_eigen.create_omega_accelerate(
        exact=Nev_src, N_eigen=N_eigen, N_sum=[blocks_per_group * retained] * len(N_eigen),
        N_extract=[retained] * len(N_eigen), noise=noise, conserved=True
    )

if rank == 0:
    print(f'load eigen and calculate VdV use time {(time.perf_counter() - st_eigen):.3f} s')

corr_2pt_matrix = backend.zeros((len(Mom_sink), Nt, Nt//size), dtype=complex)
corr_3pt = {nev: backend.zeros((len(Mom_sink), 2, Nt, Nt//size), dtype=complex) for nev in selections}

for t_src in range(Nt):
    st_mpi_time = time.perf_counter()
    t_sep_sink = (t_src + t_sep) % Nt
    src_VdV = get_mpi_data(data=sink_VdV[t_src//size], mdtype='Bcast', root=t_src%size).conj()
    sink_3pt_VdV = get_mpi_data(data=sink_VdV[t_sep_sink//size], mdtype='Bcast', root=t_sep_sink%size)

    # 只读映射。各 rank 按全局时间读取所需切片，源、汇和旁观夸克只用前 50 个精确模。
    peram_src = backend.load(peram_dir / f't{t_src:03d}_{tag}', mmap_mode='r')
    peram_sep = backend.load(peram_dir / f't{t_sep_sink:03d}_{tag}', mmap_mode='r')
    sink_times, _, sink_indices = get_mpi_tlist(Nt=Nt, t=range(t_src, t_src + Nt//2), gtype='Scatter')
    for t, local_t in zip(sink_times, sink_indices):
        peram_2pt = peram_src[t, ..., :Nev_src, :Nev_src]
        corr_2pt_matrix[:, t_src, local_t] = 1.0 * cached_contract(
            'manb,cedf,ac,em,Mbd,Mfn->M',
            peram_2pt, seq_peram(peram_2pt), gamma(5), gamma(5),
            src_VdV, sink_VdV[local_t]
        )

    peram_u_src_seq_3pt = seq_peram(peram_src[t_sep_sink, ..., :Nev_src, :Nev_src])
    curr_times, _, curr_indices = get_mpi_tlist(Nt=Nt, t=range(t_src, t_src + t_sep + 2), gtype='Scatter')
    for t, local_t in zip(curr_times, curr_indices):
        t_next = (t + 1) % Nt
        for nev, indices in selections.items():
            # 先取时间片，再选倒数第二轴。seq_peram 会交换两个矢量轴。
            peram_u_src = peram_src[t][..., indices, :Nev_src]
            peram_u_src_max = peram_src[t_next][..., indices, :Nev_src]
            peram_u_sep = seq_peram(peram_sep[t][..., indices, :Nev_src])
            peram_u_sep_max = seq_peram(peram_sep[t_next][..., indices, :Nev_src])
            corr_3pt[nev][:, 0, t_src, local_t] = 1.0 * cached_contract(
                'codp,manb,gehf,ac,em,og,Mbd,fn,Mph->M',
                peram_u_src_seq_3pt, peram_u_src_max, peram_u_sep,
                gamma(5), gamma(4) - gamma(0), gamma(5),
                src_VdV, curr_VdV[nev][local_t, 0], sink_3pt_VdV
            )
            corr_3pt[nev][:, 1, t_src, local_t] = 1.0 * cached_contract(
                'codp,manb,gehf,ac,em,og,Mbd,fn,Mph->M',
                peram_u_src_seq_3pt, peram_u_src, peram_u_sep_max,
                gamma(5), gamma(4) + gamma(0), gamma(5),
                src_VdV, curr_VdV[nev][local_t, 1], sink_3pt_VdV
            )

    if rank == 0:
        print(f'tsrc {t_src} use time {(time.perf_counter() - st_mpi_time):.3f} s')

for nev in selections:
    corr_3pt[nev] = get_mpi_data(data=corr_3pt[nev], mdtype='TGather', root=0, axis=-1)
corr_2pt_matrix = get_mpi_data(data=corr_2pt_matrix, mdtype='TGather', root=0, axis=-1)

if rank == 0:
    path = Path(f'/public/home/sush/distillation/pion/result/C24P29/Px0Py0Pz0/ENV_50/conf{conf_id}')
    path.mkdir(parents=True, exist_ok=True)
    print('save_path:', path)
    suffix = 'stout_smear_20_0.12_src50_sink50'
    backend.save(path / f'corr_2pt_{suffix}.2.npy', corr_2pt_matrix[0])
    for nev in selections:
        corr_3pt[nev] = corr_3pt[nev][0].sum(axis=0)
        backend.save(path / f'corr_3pt_conserved_tsep{t_sep}_{suffix}_curr{nev}.2.npy', corr_3pt[nev])

    if args.compare:
        sources = np.arange(Nt)
        print('tau  Re<C3_650>  Re<C3_640>  difference  relative_difference')
        for tau in range(t_sep + 2):
            curr = (sources + tau) % Nt
            full = corr_3pt[Nev_full][sources, curr].real.mean()
            reduced = corr_3pt[Nev_max][sources, curr].real.mean()
            diff = reduced - full
            relative = diff / full if full != 0 else np.nan
            print(f'{tau:3d} {full:.10e} {reduced:.10e} {diff:+.10e} {relative:+.4%}')
