import numpy as np
N = 7
Nt = 128
Mom = [[0, 0, 0], [1, 0, 0],[2, 0, 0], [3, 0, 0]]

A = np.zeros((N, len(Mom), 128, 128), dtype = complex)

for i, conf_id in enumerate([3000, *[x for x in range(3100, 3210, 20)]]):
    for Mom_indx, Mom_list in enumerate(Mom):
        A[i, Mom_indx] = np.load(f'/public/home/sush/distillation/pion/result/F64P13/Px{Mom_list[2]}Py{Mom_list[1]}Pz{Mom_list[0]}/ENV_300/conf{conf_id}/corr_2pt_e300_stout_smear_10_0.12.npy')

from lqcddb import loop_tsrc, meff, Jackknife
B = loop_tsrc(A, indx = [-2, -1])
C = Jackknife(B, Nconf_axes = 0, only_sample = True)['data_sample']
D = meff(C.real, alttc = 0.07753, Nt_axes = -1, Nconf_axes = 0, meff_type = 'cosh')


print(D['data_mean'][..., :30])
print(D['data_err'][..., :30])
