"""Integer factorization for stress cases and 80-digit inversion of critical shots."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from decimal import Decimal
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv, argparse,sys
import numpy as np
from layout import WORK as H, CALCULATIONS
D=H
sys.path.insert(0,str(CALCULATIONS/'s3_precision/replay'))
from deep import gap_fixed, gap_mp
T=[Decimal(z) for z in (D/'data/temps.txt').read_text().splitlines()]
@lru_cache(None)
def coordinates(k):
    return np.memmap(D/'data'/(k+'.bin'),'<f8','r',shape=(25,9000 if k=='gas' else 20000,55,2))
def work(args):
    k,t,i,mp=args
    pos=list(map(tuple,coordinates(k)[t,i].tolist()))
    res=gap_fixed(pos,T[t],210)
    check=''
    if mp:
        fp=gap_fixed(pos,T[t],256)
        other=gap_mp(pos,T[t],80)
        assert res[:2]==fp[:2]==other[:2],(args,res,fp,other)
        assert abs(res[2]-other[2])<Decimal('1e-26'),(args,res,other)
        assert abs(fp[2]-other[2])<Decimal('1e-40'),(args,fp,other)
        check=str(other[2])
    return (k,t,str(T[t]),i,*res,check)
def selection(group):
    gas=group=='gas'
    names=['gas'] if gas else ['control','control_noise']
    b=np.load(H/('gas_base.npz' if gas else 'baseline.npz'))
    for j,k in enumerate(names):
        a=np.fromfile(D/group/'dd'/(k+'.bin'),'<f8').reshape(25,-1,6)
        def mine(arr):
            m=np.zeros(arr.shape,dtype=bool)
            m[np.arange(25),np.argmin(arr,axis=1)]=True
            return m
        change=(a[...,0]!=b['pair'][j])|((a[...,2]>0)!=b['attractive'][j])
        tiny=(a[...,3]<1e-6)
        extreme=mine(a[...,3])|mine(abs(a[...,2]))|mine(-a[...,4])
        select=change|extreme|(a[...,3]<=1e-4)
        if not gas:select|=b['screen'][j]
        mp=change|tiny
        for scores in (a[...,3],abs(a[...,2]),-a[...,4]):
            mp[np.unravel_index(np.argmin(scores),scores.shape)]=True
        print(k,'210-bit checks',select.sum(),'strongest pair or sign changes',change.sum(),'80-digit checks',mp.sum(),flush=True)
        for t,i in np.argwhere(select):
            yield k,int(t),int(i),bool(mp[t,i])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['gas','controls'])
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    jobs=sorted(selection(args.group),key=lambda j:not j[-1])
    temp=H/(args.group+'_fixed.tmp')
    with ProcessPoolExecutor(max_workers=args.workers) as pool,temp.open('w',newline='',encoding='ascii') as fh:
        w=csv.writer(fh);w.writerow(('group','t_index','tau','shot','pair','attractive','gap','gap_80'))
        for i,row in enumerate(pool.map(work,jobs,chunksize=2)):
            w.writerow(row)
            if (i+1)%250==0:fh.flush();print(i+1,flush=True)
    temp.replace(temp.with_suffix('.csv'))
    print('complete',len(jobs))
if __name__=='__main__':main()
