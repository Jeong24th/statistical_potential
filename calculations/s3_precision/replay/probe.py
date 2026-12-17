"""Diagnostic only. Record all four score components for the top two pairs at three difficult shots."""
from pathlib import Path
import json,numpy as np
from decimal import Decimal as D, localcontext
import shutil
from deep import load_plan
temps,plan=load_plan()
rows=json.loads(Path('cases_80.json').read_text())
scratch=Path('probe')
(scratch/'data').mkdir(exist_ok=True,parents=True)
c=Path('S3Quad.cs').read_text()
# Expose unrounded scores for two pairs from exactly the same arithmetic.
c=c.replace('const int Max=55,Fields=6;', 'const int Max=55,Fields=8;')
a=c.index('            result[o]=')
b=c.index('\n        }',a)
c=c[:a]+'''            for(int rank=0;rank<2;rank++){
                int code=rank==0?winner[b]:other[b], slot=(code/55)*n+(code%55);
                D val=mul(a[slot],scale0[slot]);
                int p=o+rank*4;
                result[p]=-val.h.GetElement(b);
                result[p+1]=-val.l.GetElement(b);
                result[p+2]=-val.m.GetElement(b);
                result[p+3]=-val.q.GetElement(b);
            }'''+c[b:]
(scratch/'S3Quad.cs').write_text(c,encoding='utf8')
shutil.copyfile('run_quad.ps1',scratch/'run_quad.ps1')
constants=np.fromfile('quadcoeffs.bin','<f8').reshape(-1,4)
factors=[constants[:42]]
lines=[]
for i,row in enumerate(rows):
    name=row['variant']
    raw,n,f=plan[name]
    ix=list(plan).index(name)
    t=temps.index(D(str(row['temperature'])))
    k=600*'ABC'.index(row['run'])+row['shot']
    x=np.memmap(raw,dtype='<f8',mode='r',shape=(25,1800,n,2))
    np.tile(x[t,k],(4,1,1)).tofile(scratch/f'data/q{i}.bin')
    lines.append(f'q{i}\tdata/q{i}.bin\t{n}\t{f}')
    factors.append(np.tile(constants[42+25*ix+t],(25,1)))
np.vstack(factors).tofile(scratch/'quadcoeffs.bin')
(scratch/'data/plan.tsv').write_text('\n'.join(lines)+'\n',encoding='ascii')
if __name__=='__main__':
    import sys
    if '--check' in sys.argv:
        out=[]
        with localcontext() as context:
            context.prec=100
            for i,case in enumerate(rows):
                d=np.fromfile(scratch/f'quad/q{i}.bin','<f8').reshape(4,2,4)[0]
                for j,item in enumerate([case['winner'],case['second']]):
                    v=sum(D.from_float(float(x)) for x in d[j])
                    m=D(item['signed_weight'])
                    z=abs((v-m)/m)
                    out.append(dict(variant=case['variant'],shot=case['shot'],rank=j+1,
                                    limbs=d[j].tolist(),relative_error=str(z)))
                    print(case['variant'],case['shot'],j+1,format(z,'.5e'))
                    assert z < D("1e-42")
        Path('limb_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
