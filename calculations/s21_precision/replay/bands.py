"""Recreate all S21 estimates and simultaneous bands from the verified classifications."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,sys
import numpy as np
from layout import WORK as H, CALCULATIONS as C
P=C/'comparison'
sys.path.insert(0,str(P))
from audit import write_table, table
import compare,paired
def roots(t,p):
    p=np.asarray(p)-.5
    return sorted(list(t[p==0])+[float(t[i]-(t[i+1]-t[i])*p[i]/(p[i+1]-p[i])) for i in np.flatnonzero(p[1:]*p[:-1]<0)])
def main():
    rows=table(H/'gas_temperatures.csv')+table(H/'controls_temperatures.csv')
    assert len(rows)==75
    write_table('all_temperatures.csv',rows)
    long=np.load(H/'gas_high.npz')
    controls=np.load(H/'controls_high.npz')
    short=np.load(C/'s3_precision/high_precision.npz')
    t=controls['temps']
    np.testing.assert_array_equal(long['temps'],t)
    np.testing.assert_array_equal(short['temps'],t)
    f=long['gas_attractive'].reshape(25,3,3000)
    x=controls['control_attractive']
    y=controls['control_noise_attractive']
    counts=np.stack([np.bincount(z,minlength=4) for z in 2*x+y])
    np.testing.assert_array_equal(counts,controls['joint'])
    ctrl=np.empty(25,dtype=[('T','<f8'),('shots','i8'),('P_att','<f8'),('attractive','i8')])
    ctrl['T']=t;ctrl['shots']=20000;ctrl['attractive']=x.sum(axis=1);ctrl['P_att']=x.mean(axis=1)
    q=np.stack([x.mean(axis=1),y.mean(axis=1)],axis=1)
    a=short['attractive']
    names=list(short['names'])
    base=a[names.index('base')].reshape(25,3,600)
    noise=a[[names.index(f'noise015_{i:02d}') for i in range(16)]].mean(axis=0).reshape(25,3,600)
    gas=np.stack([base,noise],axis=-1)
    p=gas.mean(axis=(1,2))
    d=p-q
    est=np.column_stack([d,d[:,1]-d[:,0]])
    A=np.loadtxt(P/'difference.csv',delimiter=',',skiprows=1)
    BC=np.loadtxt(P/'paired.csv',delimiter=',',skiprows=1)
    s=json.loads((P/'statistics.json').read_text())
    w=json.loads((P/'paired_statistics.json').read_text())
    assert compare.B==paired.B==s['replicates']==w['replicates']==10000
    report=dict(replicates=10000,primary_block=20,gas_crossings=roots(t,f.mean(axis=(1,2))),control_crossings=roots(t,q[:,0]),noisy_crossings=roots(t,q[:,1]),blocks={})
    for block in (20,10,50):
        a,h=compare.differences(f,ctrl,block,[compare.SEED,0,block])
        half=paired.bootstrap(gas,counts,est,block)
        vals=np.array([h,*half])
        curves=np.column_stack([a[:,3],est])
        exact=[s['ideal'][str(block)]['halfwidth']]+[w['blocks'][str(block)][key]['halfwidth'] for key in ('D0','D015','change')]
        np.testing.assert_allclose(vals,exact,atol=1e-14,rtol=0)
        info={}
        for i,z in enumerate(['long_D0','paired_D0','paired_D015','change']):
            out=np.abs(curves[:,i])>vals[i]
            info[z]=dict(halfwidth=float(vals[i]),excludes_zero=int(out.sum()),tau=t[out].tolist())
            if i:np.testing.assert_array_equal(t[out],w['blocks'][str(block)][['D0','D015','change'][i-1]]['temperatures_excluding_zero'])
        report['blocks'][str(block)]=info
        if block==20:
            bctab=np.column_stack([t,p,q,*[v for m,r in zip(est.T,half) for v in (m,m-r,m+r)]])
            np.testing.assert_allclose(a,A,rtol=0,atol=1e-14)
            np.testing.assert_allclose(bctab,BC,rtol=0,atol=1e-14)
            report['max_absolute_table_difference']=float(max(abs(a-A).max(),abs(bctab-BC).max()))
            data=np.column_stack((a,bctab[:,1:]))
            columns=['tau','F_long','ind0','Dlong','Dlong_lo','Dlong_hi','F_short0','F_short015','ind0_paired','ind015','D0','D0_lo','D0_hi','D015','D015_lo','D015_hi','change','change_lo','change_hi']
            write_table('fig_s21.csv',[dict(zip(columns,row,strict=True)) for row in data])
        print(block,vals,(abs(curves)>vals).sum(axis=0))
    print('crossings',report['gas_crossings'],'max table difference',report['max_absolute_table_difference'])
    (H/'bands.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
