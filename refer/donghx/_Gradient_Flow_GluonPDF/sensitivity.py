"""Check sensitivity to the sample count and covariance eigenmode cutoff."""

import numpy as np

from run import ROOT, LABEL, STAT, paper


def main():
    with np.load(ROOT/'audited_lines.npz',allow_pickle=False) as data:
        z, radii, confs, raw = (data[key] for key in ('z_fm','rf_fm','confs','raw'))
    use = z>2*radii[-1]
    rows = []
    settings = [('all_976',slice(None),cut) for cut in (None,1e-8,1e-6,1e-4)]
    settings.extend([('first_961',slice(961),1e-8),('last_961',slice(-961,None),1e-8)])
    for label, selection, cutoff in settings:
        logs = STAT.log_statistics(raw[selection],confs[selection],1)
        central = logs['mean'][...,use]
        samples = logs['replicas'][...,use]
        for i,rep in enumerate(paper.REPS):
            result, detail = paper.FIT.two_stage(
                central[:-1,i]-central[-1,i], samples[:,:-1,i]-samples[:,[-1],i],
                z[use],radii,tuple(range(len(radii)-1)),len(radii)-1,
                STAT.jackknife_covariance,cutoff,compare_h3=False)
            rows.append(dict(sample=label,nconf=logs['Ncfg_used'],
                             cutoff='full' if cutoff is None else cutoff,representation=rep,
                             status=result['status'],A=result['A'],A_sd=result['A_sd'],
                             stage1_chi2_dof_max=result.get('stage1_chi2_dof_max'),
                             stage1_Q_min=result.get('stage1_Q_min'),
                             stage2_chi2_dof=result.get('flow_chi2_dof'),stage2_Q=result.get('flow_Q'),
                             stage2_rank=result.get('flow_effective_rank')))
    STAT.write_csv(ROOT/'sensitivity.csv',rows)


if __name__=='__main__':
    main()
