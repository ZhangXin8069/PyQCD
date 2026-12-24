import csv
def table(file):
    with open('results/'+file+'.csv') as f:
        return list(csv.DictReader(f))
def v(x):return float(x)
print('summary')
for r in table('summary'):
    if r['n']=='all' or (r['operator']!='both' and r['subset']=='all'):print(' '.join(f"{x}={r[x][:6]}" for x in r))
for op in ['TU_minus_SU','TU']:
    print(op)
    for n in ['0','3','4','5','6']:
        print('n',n)
        for x,e in zip([r for r in table('pointwise') if r['n']==n and r['operator']==op and r['z_a']!='0'],[r for r in table('adjacent_fits') if r['n']==n and r['operator']==op]):
            print(f"{int(x['z_a']):2} {v(x['A']):.4g}({v(x['sd_A']):.2g}) {v(x['B']):.4g}({v(x['sd_B']):.2g})  pull={v(x['paired_pull']):.2f}  Q={v(e['Q']):.2g}  snr={v(e['min_snr']):.2f}  flip={v(e['max_flip_fraction']):.3f}  Q_A={v(x['A_Q']):.2g}")
