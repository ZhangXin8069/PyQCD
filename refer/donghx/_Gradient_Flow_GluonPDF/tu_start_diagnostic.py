"""Quantify the local TU normalization's effect on the reconstructed samples."""

import numpy as np

from fit import ROOT, MOMENTA, table


def main():
    rows = []
    with np.load(ROOT/'flow01/matrix.npz',allow_pickle=False) as data:
        boot = data['M_boot_selected'][:,0]
        local = boot[:,:,0]
        shape = boot/local[:,:,None]
        frozen = local.mean(axis=0)[:,None]*shape
        full_sd = boot.std(axis=0,ddof=1)
        frozen_sd = frozen.std(axis=0,ddof=1)
        for p,n in enumerate(MOMENTA):
            for j,z in enumerate(data['z_fm']):
                rows.append(dict(n=n,z_a=j,z_fm=z,rf_fm=float(data['rf_fm']),
                                 full_bootstrap_sd=full_sd[p,j],frozen_start_sd=frozen_sd[p,j],
                                 frozen_over_full_sd=frozen_sd[p,j]/full_sd[p,j]))
    table(ROOT/'tu_start_uncertainty_rf0p21227.csv',rows)


if __name__=='__main__':
    main()
