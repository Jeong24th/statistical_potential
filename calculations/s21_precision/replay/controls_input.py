"""Recreate both observations of the exact same 500,000 control shots."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import csv, hashlib, json, sys
import numpy as np
from layout import CALCULATIONS as C, WORK as HERE, REFERENCE, read_json, check_digest
sys.path.insert(0,str(C/'control'))
import control
D=HERE/'data'
D.mkdir(parents=True,exist_ok=True)
def digest(p):
    with p.open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
names=['control','control_noise']
meta=[]
tables=[list(csv.DictReader((C/f'control/{n}.csv').read_text().splitlines())) for n in names]
with (D/'control.tmp').open('xb') as clean,(D/'control_noise.tmp').open('xb') as noisy:
    for i,t in enumerate(control.TEMPS):
        x,info=control.sample(t,i,20000)
        for table in tables:
            r=table[i]
            assert float(r['T'])==t and int(r['shots'])==20000
            np.testing.assert_allclose(float(r['m2_sample']),info['m2_sample'],rtol=2.e-15)
        rng=np.random.default_rng(np.random.SeedSequence([control.SEED,i,1]))
        y=x+rng.normal(0.,.15,size=x.shape)
        assert x.shape==y.shape==(20000,55,2)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        meta.append(dict(tau=t,clean=hashlib.sha256(x.tobytes()).hexdigest(),noisy=hashlib.sha256(y.tobytes()).hexdigest(),**info))
        x.astype('<f8',copy=False).tofile(clean)
        y.astype('<f8',copy=False).tofile(noisy)
        print(i,t,info['m2_sample'],flush=True)
expected = read_json(REFERENCE/'controls_input.json')['sha256']
for n in names:
    check_digest(D/(n+'.tmp'), expected[n])
    (D/(n+'.tmp')).rename(D/(n+'.bin'))
(D/'temps.txt').write_text('\n'.join(map(str,control.TEMPS))+'\n',encoding='ascii')
(HERE/'controls_input.json').write_text(json.dumps(dict(seed=control.SEED,shots_per_temperature=20000,sigma=0.15,sha256={n:digest(D/(n+'.bin')) for n in names},per_temperature=meta),indent=2)+'\n',encoding='utf8')
