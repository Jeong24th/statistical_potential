"""Gate the high-precision test on shot-by-shot reproduction of the archive."""
import os,json,hashlib
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from layout import WORK as H, CALCULATIONS, REFERENCE, read_json, check_digest
D=H/'data'
C=CALCULATIONS/'comparison'
orig=H/'inputs'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    expected=json.loads((C/'long_run_inputs.json').read_text())
    T=np.loadtxt(D/'temps.txt')
    base=np.load(C/'fermi_signs.npz')
    np.testing.assert_array_equal(base['temps'],T)
    pair=np.zeros((1,25,9000),dtype=np.uint16)
    att=base['signs'].reshape(1,25,9000)
    hashes={}
    runs={}
    dest=D/'gas.tmp'
    full=np.memmap(dest,'<f8','w+',shape=(25,9000,55,2))
    ii,jj=np.triu_indices(55,1)
    for r,label in enumerate('ABC'):
        file=orig/f'N55_run{label}.npz'
        p=H/'long_replay'/f'N55_run{label}.npy'
        check_digest(file,expected[file.name])
        check_digest(p,read_json(REFERENCE/'gas_input.json')['positions'][label])
        ref=np.load(file)
        np.testing.assert_array_equal(ref['temps'],T)
        o=ref['obs']
        np.testing.assert_array_equal(o[...,4]>0,base['signs'][:,r])
        x=np.load(p,mmap_mode='r')
        assert x.shape==(25,3000,55,2) and x.dtype==np.float64
        hashes[label]=digest(p)
        full[:,r*3000:(r+1)*3000]=x
        derived=np.empty_like(o)
        for ti,t in enumerate(T):
            b=np.sinh(1/t)
            w=1.0/np.cosh(0.5/t)
            for i in range(0,3000,100):
                z=x[ti,i:i+100]
                d2=(z[:,:,None,0]-z[:,None,:,0])**2+(z[:,:,None,1]-z[:,None,:,1])**2
                K=np.exp(-d2/(2*b))
                W=(np.linalg.inv(K)*K)[:,ii,jj]
                F=np.sqrt(d2[:,ii,jj])*np.abs(W)
                loc=F.argmax(axis=1)
                pair[0,ti,r*3000+i:r*3000+i+100]=ii[loc]*55+jj[loc]
                sign,ld=np.linalg.slogdet(K)
                assert np.all(sign==1)
                d=derived[ti,i:i+100]
                d[:,:3]=np.sort(np.sqrt(np.sum(z*z,axis=2)),axis=1)[:,:3]
                d[:,3]=(W>0).mean(axis=1)
                d[:,4]=np.where(W[np.arange(len(z)),loc]>0,1.,-1.)
                d[:,5]=(2.0/b**2)*F.max(axis=1)
                d[:,6]=ld-0.5*b*w**2*np.sum((z*z).reshape(100,-1),axis=1)
        runs[label]=dict(exact=(o==derived).sum(axis=(0,1)).tolist(),max_abs_diff=np.abs(o-derived).max(axis=(0,1)).tolist())
        print(label,runs[label],flush=True)
        np.testing.assert_array_equal(o.view('u8'),derived.view('u8'))
    full.flush()
    del full
    check_digest(dest,read_json(REFERENCE/'gas_input.json')['combined'])
    dest.replace(D/'gas.bin')
    np.savez_compressed(H/'gas_base.npz',pair=pair,attractive=att)
    (H/'gas_input.json').write_text(json.dumps(dict(source=expected,positions=hashes,combined=digest(D/'gas.bin'),runs=runs),indent=2)+'\n')
if __name__=='__main__':main()
