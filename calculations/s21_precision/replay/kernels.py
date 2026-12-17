"""Use the three already audited kernels on 25-temperature S21 arrays."""
import sys,subprocess,hashlib,json,shutil,argparse
from layout import WORK as HERE, CALCULATIONS
K=CALCULATIONS/'s3_precision/replay'
D=HERE
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['controls','gas'])
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--methods',nargs='+',default=['dd','chol','quad'])
    a=p.parse_args()
    out=D/a.group
    names,n=(['control','control_noise'],20000) if a.group=='controls' else (['gas'],9000)
    (out/'data').mkdir(parents=True,exist_ok=True)
    for k in names:
        assert (D/'data'/(k+'.bin')).stat().st_size==25*n*55*16
    (out/'data/plan.tsv').write_text(''.join(f'{k}\t../data/{k}.bin\t55\t1\n' for k in names),encoding='ascii')
    shutil.copyfile(D/'data/temps.txt',out/'data/temps.txt')
    assert len((out/'data/temps.txt').read_text().splitlines())==25
    log={}
    for file in ['S3Cholesky.cs','S3Kernel.cs','S3Quad.cs','run.ps1','run_cholesky.ps1','run_quad.ps1','coeffs.py','quadcoeffs.py']:
        src=K/file
        s=src.read_text(encoding='utf8')
        # Keep canonical LF source and CRLF scratch hashes on every platform.
        source_hash = hashlib.sha256(s.encode('utf8')).hexdigest()
        if file.endswith('.cs'):
            assert s.count('j/1800')==1 and s.count('count>45000')==1
            s=s.replace('j/1800',f'j/{n}').replace('count>45000',f'count!={25*n}')
        (out/file).write_text(s,encoding='utf8',newline='\r\n')
        log[file]={'original':source_hash,'run':sha(out/file)}
    (HERE/(a.group+'_kernel_hashes.json')).write_text(json.dumps(log,indent=2)+'\n')
    for fn in ['coeffs.py','quadcoeffs.py']:
        subprocess.run([sys.executable,'-B',fn],cwd=out,check=True)
    for key in a.methods:
        file={'dd':'run.ps1','chol':'run_cholesky.ps1','quad':'run_quad.ps1'}[key]
        subprocess.run([shutil.which('pwsh'),'-NoLogo','-NoProfile','-NonInteractive','-File',str(out/file),'-Workers',str(a.workers),'-Count',str(n*25)],cwd=out,check=True)
if __name__=='__main__':main()
