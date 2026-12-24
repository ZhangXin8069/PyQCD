import os
import sys

test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/public/home/sush/distillation/')

from function_contraction import *
from bi_reorder import reorder_bi

from opt_einsum import contract, contract_path

import time

from math import prod
from typing import List
import numpy as np

set_backend('numpy')
backend = get_backend()

lattice_size = [24, 24, 24, 72]
grid_size = [1, 1, 1, 24]

# param = creat_param(
#     sink_operators = [['d^d', 'gamma_sink', 'u', 1]],
#     source_operators = [['u^d', 'gamma_source', 'd', -1]]
# )

# param_data = param.data()

peram_root = os.environ.get('C24P29_PERAM_ROOT', '/nexdata/project/lqcd/sush/perambulators')
conf_id = sys.argv[1]
# 权重参数：每组的两个首矢量移入精确部分，每个子块剩余 D-1 维。
exact_eigen = 60
N_eigen = [98, 198, 298, 498, 798]
N_sum = [18, 18, 18, 18, 18]
N_extract = [9, 9, 9, 9, 9]
noise_eigen = 500

# 原始文件名及重排前的布局。
exact_eigen_name = 50
N_eigen_name = [100, 200, 300, 500, 800]
N_sum_name = [20, 20, 20, 20, 20]
N_extract_name = [10, 10, 10, 10, 10]
noise_eigen_name = 500

Nev_total = exact_eigen + sum(N_sum) + noise_eigen
if Nev_total != exact_eigen_name + sum(N_sum_name) + noise_eigen_name:
    raise ValueError("BI reordering must preserve the number of vectors")

Nev_max = Nev_total

# corr = distillation_func(
#     conf_id = conf_id,
#     param = param_data,
    
#     lattice_size = lattice_size, # Nx, Ny, Nz, Nt 
#     grid_size = grid_size, 
    
#     backend = backend.__name__
# )

mpinit(grid_size = grid_size, latt_size = lattice_size, backend = backend.__name__)

comm = getMPIComm()
rank = getMPIRank()
size = getMPISize()

Nx, Ny, Nz, Nt = lattice_size
Gt = Nt//size

V_list = [x for x in range(Nx**3)][rank*(Nx**3//size):(rank+1)*(Nx**3//size)]
V_max = Nx**3

eigen = corr_eigvecs(Nx = Nx)
# 按动量壳分别生成 gamma，不能把不同长度的 gamma 列表直接拼接。
mom_modes = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 2]]
Mom_link = []
mom_groups = []
if rank == 0:
    print(f'C24P29 conf={conf_id} Nev={Nev_max} exact={exact_eigen} N_eigen={N_eigen} '
          f'N_sum={N_sum} N_extract={N_extract} noise={noise_eigen}')
for mode in mom_modes:
    directions = creat_mom_list(Mom=mode, fix_Q2=True)
    mom_slice = slice(len(Mom_link), len(Mom_link) + len(directions))
    Mom_link.extend(directions)
    _, _, indices, matrices = PFF_Mom_to_gamma_new(directions, allow_t=False)
    mom_groups.append((mom_slice, indices, matrices))

mu_indx = [row for _, indices, _ in mom_groups for row in indices]
max_mu = max(len(row) for row in mu_indx)
phase_link = backend.empty((len(Mom_link), len(V_list), Nc), dtype=complex)
for i, mom in enumerate(Mom_link):
    phase_link[i] = eigen.phase_exp_2pt(Mom=mom).reshape(V_max, Nc)[V_list]

bubble_light_matrix = backend.zeros((len(Mom_link), max_mu, Nt), dtype=complex)
bubble_strange_matrix = backend.zeros_like(bubble_light_matrix)

omega1 = eigen.create_omega_accelerate(
    exact = exact_eigen,
    N_eigen = N_eigen,
    N_sum = N_sum,
    N_extract = N_extract,
    noise = noise_eigen,
    dim = 1
)

vectors = np.zeros((Gt, Nev_max, Nx, Nx, Nx, Nc), dtype = complex)
# disconnect
for t_src in range(Gt):
    eigvecs = backend.load(f'/nexdata/project/lqcd/sush/eigensystem/beta6.20_mu-0.2770_ms-0.2400_L24x72/{conf_id}/{conf_id}_t{(t_src + rank*Gt):03d}_e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12.npy')
    vectors[t_src] = reorder_bi(eigvecs, 'vector', exact_eigen_name, N_extract_name)
    del eigvecs

vectors_tmp = np.zeros((Nt, Nev_max, len(V_list), Nc), dtype = complex)

for rank_indx in range(size):
    vectors_tmp[rank_indx * Gt:(rank_indx + 1)*Gt] = get_mpi_data(data = vectors.reshape(Gt, Nev_max, V_max, Nc), mdtype = 'Scatter', axis = 2, root = rank_indx)

del vectors

for t_src in range(Nt):
    if rank == 0:
        st_load_time = time.perf_counter()

        try:
            prop_bubble_light = np.load(f'{peram_root}/beta6.20_mu-0.2770_ms-0.2400_L24x72/light/{conf_id}/t{t_src:03d}_tsink{t_src:03d}_gen_e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12.npy')
            prop_bubble_strange = np.load(f'{peram_root}/beta6.20_mu-0.2770_ms-0.2400_L24x72/strange/{conf_id}/t{t_src:03d}_tsink{t_src:03d}_gen_e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12.npy')
            
            prop_bubble_light = prop_bubble_light.reshape(1, V_max, Ns, Ns, Nc, Nev_max)
            prop_bubble_strange = prop_bubble_strange.reshape(1, V_max, Ns, Ns, Nc, Nev_max)
            
        except Exception as exc:
            print(f'load failed: conf={conf_id} t={t_src} {exc}', flush=True)
            comm.Abort(1)
            
    else:
        prop_bubble_light = None
        prop_bubble_strange = None
        
    if rank == 0:
        print(f'load prop use time {(time.perf_counter() - st_load_time):.3f} s of tsrc {t_src}')
        
    prop_bubble_light = get_mpi_data(data = prop_bubble_light, mdtype = 'Scatter', axis = 1)
    prop_bubble_strange = get_mpi_data(data = prop_bubble_strange, mdtype = 'Scatter', axis = 1)
    
    # 只在各 rank 的局域切片上重排源指标，避免在 rank 0 复制整份传播子。
    prop_bubble_light = reorder_bi(prop_bubble_light, 'gen', exact_eigen_name, N_extract_name)
    prop_bubble_strange = reorder_bi(prop_bubble_strange, 'gen', exact_eigen_name, N_extract_name)

    st_cal_time = time.perf_counter()
    
    # 先收缩与动量无关的本征矢指标。四个动量壳共用同一份局域自旋矩阵。
    weighted_vectors = vectors_tmp[t_src].conj() * omega1[:, None, None]
    for prop, bubble in ((prop_bubble_light, bubble_light_matrix),
                         (prop_bubble_strange, bubble_strange_matrix)):
        local_loop = contract('Vijcn,nVc->Vijc', prop[0], weighted_vectors)
        for mom_slice, indices, mu_gamma in mom_groups:
            bubble[mom_slice, :indices.shape[1], t_src] = contract(
                'Vijc,MVc,MGji->MG', local_loop, phase_link[mom_slice], mu_gamma,
                optimize='optimal')
    del prop, weighted_vectors, local_loop

    if rank == 0:
        print(f'cal bubble use time {(time.perf_counter() - st_cal_time):.3f} s of tsrc {t_src}')
        
    del prop_bubble_light, prop_bubble_strange

bubble_light_matrix = get_mpi_data(data = bubble_light_matrix, mdtype = 'Gather', root = 0)
bubble_strange_matrix = get_mpi_data(data = bubble_strange_matrix, mdtype = 'Gather', root = 0)

if rank == 0:
    bubble_light_matrix = bubble_light_matrix.sum(0)
    bubble_strange_matrix = bubble_strange_matrix.sum(0)
    
    for Mom_indx, Mom_list in enumerate(Mom_link[:]):
        corr_save_path = f'/public/home/sush/distillation/pion_form_factor/result_gen/{Nx}x{Nt}/Px{Mom_list[2]}Py{Mom_list[1]}Pz{Mom_list[0]}/ENV_50/conf{conf_id}'
        import pathlib

        path = pathlib.Path(corr_save_path)

        if path.exists():
            print('save_path:',corr_save_path)
        
        else:
            path.mkdir(parents = True, exist_ok = True)
            print('mkdir_save_path:',corr_save_path)

        for mu_indx_1, mu in enumerate(mu_indx[Mom_indx]):
            # backend.save(f'{corr_save_path}/corr_2pt_gamma{(mu):02d}_gen_stout_smear_20_0.12_src50.npy', corr_2pt_mu_matrix[Mom_indx, mu_indx_1])
            backend.save(f'{corr_save_path}/corr_bubble_light_gamma{(mu):02d}_gen_stout_smear_20_0.12_src{Nev_max}_exact{exact_eigen}.npy', bubble_light_matrix[Mom_indx, mu_indx_1])
            backend.save(f'{corr_save_path}/corr_bubble_strange_gamma{(mu):02d}_gen_stout_smear_20_0.12_src{Nev_max}_exact{exact_eigen}.npy', bubble_strange_matrix[Mom_indx, mu_indx_1])
            backend.save(f'{corr_save_path}/corr_bubble_u-s_gamma{(mu):02d}_gen_stout_smear_20_0.12_src{Nev_max}_exact{exact_eigen}.npy', bubble_light_matrix[Mom_indx, mu_indx_1] - bubble_strange_matrix[Mom_indx, mu_indx_1])
