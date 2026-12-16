"""Quick independent comparison using only the Python standard library.
No searches, gradients from optimization software, or archived V3 energies are used.
"""
from pathlib import Path
from math import cos, sin, pi, fsum, expm1, sqrt, log
import csv
def norm2(x):
    return fsum(a*a for p in x for a in p)
def center_and_normalize(p):
    x0,y0=[fsum(z)/len(p) for z in zip(*p)]
    v=[(x-x0,y-y0) for x,y in p]
    r=sqrt(norm2(v)/len(p))
    return [(x/r,y/r) for x,y in v]
def evaluate(q,t,r):
    """Return Eq. (8) and gradient divided by r at x=r*q; t=0 selects W0."""
    e=.5*r*r*norm2(q)
    a=[list(z) for z in q]
    rows=[0.]*len(q)
    for i,(x,y) in enumerate(q):
        for j in range(i):
            dx,dy=x-q[j][0],y-q[j][1]
            v=r*r*(dx*dx+dy*dy)
            if t:
                e-=t*log(-expm1(-t*v))
                b=2*t*t/expm1(t*v)
            else:
                e-=log(v)
                b=2/v
            rows[i]+=b
            rows[j]+=b
            for k,d in enumerate([dx,dy]):
                a[i][k]-=b*d
                a[j][k]+=b*d
    radial=fsum(x*u+y*v for (x,y),(u,v) in zip(q,a))
    # A = I - 2L(w), b = 2w, hence -lambda_min(A) <= 2*max(rows)-1.
    return e,radial,sqrt(norm2(a)/norm2(q)),max(0,2*max(rows)-1)
def trial(radii):
    return [(r*cos(2*pi*i/5+p),r*sin(2*pi*i/5+p))
            for r,p in zip(radii,(0,0,pi/5)) for i in range(5)]
def check(source,t,radii):
    with source.open() as f:
        p=[(float(z['x']),float(z['y'])) for z in csv.DictReader(f) if float(z['t'])==t]
    assert len(p)==15
    q=center_and_normalize(p)
    lo,hi=.01,3
    for _ in range(70):
        r=(lo+hi)/2
        if evaluate(q,t,r)[1]<0: lo=r
        else: hi=r
    E,err,rho,B=evaluate(q,t,r)
    log_res=evaluate(q,0,sqrt(14))[2]
    competitor=evaluate(trial(radii),t,1)[0]
    bound=(E-.5*r*r*err)/(1+.02*rho+.0001*B)
    print(f'{source.name}  alpha={t}   r={r:.8f}  Eq8 residual={rho:.8f}   log residual={log_res:.8g}')
    print(f'    U(Fig.4)={E:.9f} > lower bound at 1%={bound:.9f} > trial={competitor:.9f}')
    assert abs(err)<1e-10 and E>bound>competitor and rho>.35 and log_res<.00031
if __name__=='__main__':
    for stem in ('fig4.csv','fig4_arxiv.csv'):
        for t,radii in [(1.5,(.773,1.869,1.729)),(2.,(.760,1.826,1.665))]:
            check(Path(__file__).resolve().parent/'analysis'/stem,t,radii)
    print('Both temperatures and both copies passed. The quick bound uses Gershgorin discs.')
