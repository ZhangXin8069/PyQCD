"""Publish audited input revisions for identified C2 data defects."""
import sys

import numpy as np

from inputs import ROOT, NBOOT, SEED, raw


def repair(label):
    root = ROOT/label
    original = ROOT/'jobs'/'attempts'/(label+'_original_inputs')
    manifest = raw.json_read(root/'input_manifest.json')
    with np.load(root/'c2_selected.npz',allow_pickle=False) as data:
        c2,branches,times = (data[key] for key in ('c2','branches','tseps'))
    audit = []
    if label=='F32P30':
        conf = [row['conf'] for row in manifest['rows']]
        idx = conf.index('26600')
        good = np.arange(len(conf))!=idx
        scale = np.abs(c2).max(axis=(-1,-2))
        med = np.median(scale[good],axis=0)
        for j,branch in enumerate(branches):
            if scale[idx,j].max()<1.e30:
                continue
            audit.append(dict(conf=conf[idx],branch=str(branch),reason='corrupt_scale',
                              nopol_max=float(scale[idx,j,0]),pol_max=float(scale[idx,j,1]),
                              nopol_median=float(med[j,0]),pol_median=float(med[j,1])))
        assert [r['branch'] for r in audit]==['3:3','4:3','5:3','6:3']
        manifest['rows'] = [row for row in manifest['rows'] if row['conf']!='26600']
        c2 = c2[good]
    elif label=='C24P29':
        j, = np.flatnonzero(branches=='6:0')
        amplitude = np.abs(c2[:,j]).max(axis=(-1,-2))
        compare = np.abs(c2[:,branches=='6:1']).max(axis=(-1,-2)).squeeze(1)
        low = amplitude[:,0]<1.e-8
        assert np.count_nonzero(low)==554
        audit.append(dict(branch='6:0',reason='inconsistent_nopol_scales_and_suppressed_polarization',
                          affected_confs=int(low.sum()),other_scale_confs=int((~low).sum()),
                          nopol_low_median=float(np.median(amplitude[low,0])),
                          nopol_high_median=float(np.median(amplitude[~low,0])),
                          pol_median=float(np.median(amplitude[:,1])),
                          comparable_axis_pol_median=float(np.median(compare[:,1]))))
        keep = branches!='6:0'
        branches = branches[keep]
        c2 = c2[:,keep]
        manifest['slots']['6']['keys'].remove('6:0')
    else:
        raise ValueError(label)
    manifest['input_audit_exclusions'] = audit
    manifest['nconf'] = n = len(manifest['rows'])
    manifest['input_repair_sha256'] = raw.sha((ROOT/'repair_inputs.py').read_bytes())
    rng = np.random.default_rng(np.random.SeedSequence([SEED,list(raw.ENSEMBLES).index(manifest['lattice'])]))
    indices = rng.integers(n,size=(NBOOT,n),dtype=np.int32)
    weights = np.vstack((np.full(n,1./n),[np.bincount(ids,minlength=n)/n for ids in indices]))
    np.testing.assert_allclose(weights.sum(axis=1),1)
    original.parent.mkdir(exist_ok=True)
    assert not original.exists()
    pending = root.with_name(root.name+'_verified_inputs')
    pending.mkdir()
    np.savez_compressed(pending/'bootstrap.npz',boot_indices=indices,confs=[r['conf'] for r in manifest['rows']],
                        seed=SEED,nboot=NBOOT,method='iid_configuration_bootstrap',resample_size=n)
    np.savez(pending/'c2_selected.npz',c2=c2,branches=branches,tseps=times,weights=weights)
    raw.store_json(pending/'input_manifest.json',manifest)
    raw.store_json(pending/'inputs_complete.json',{
        name:raw.sha((pending/name).read_bytes()) for name in ('bootstrap.npz','c2_selected.npz','input_manifest.json')
    })
    root.rename(original)
    pending.rename(root)
    print(label,n,audit,flush=True)


if __name__=='__main__':
    repair(sys.argv[1])
