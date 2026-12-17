from pathlib import Path
import numpy as np,csv
names=[s.split('\t')[0] for s in Path("data/plan.tsv").read_text().splitlines()]
d=np.stack([np.fromfile('dd/'+k+'.bin',dtype='<f8').reshape(25,1800,6) for k in names])
assert d.shape==(27,25,1800,6) and np.all(np.isfinite(d))
winner=d[...,0].astype(int)
gap=abs(d[...,2])
runner=d[...,3]
diag=d[...,4]
# Add samples of every condition/time regardless of threshold.
def argmin_mask(x):return np.arange(1800)==np.argmin(x,axis=2)[:,:,None]
criteria={'close':runner<=1e-4,'large_inverse':diag>=1.e12,
          'min_sign_gap':argmin_mask(gap),'min_pair_gap':argmin_mask(runner),
          'max_inverse':argmin_mask(-diag)}
if Path('reference.npz').is_file():
    with np.load('reference.npz') as a:
        assert list(a['names'])==names
        criteria['binary64_change']=(a['pair']!=winner)|(a['attractive']!=(d[...,2]>0))
else:
    print('Reminder: verify all binary64 discrepancies after reference ready')
selected=np.logical_or.reduce(list(criteria.values()))
print([(n,int(m.sum())) for n,m in criteria.items()],int(selected.sum()))
def make(name,m):
    with open(name,'w',encoding='ascii',newline='') as f:
        w=csv.writer(f);w.writerow(['variant','t_index','shot'])
        for key,i,j in np.argwhere(m): w.writerow([names[key],i,j])
make('suspects.csv',selected)
small=runner<1e-6
small[7,1,1252]=True
small[7,0,616]=True
small[9,0,1583]=True
small[10,0,852]=True
if 'binary64_change' in criteria: small |= criteria['binary64_change']
make('very_close.csv',small)
