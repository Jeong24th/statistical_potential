"""Independent Cartesian BFGS + 3-radius and energy-only checks of Eq.(8).
This calculation is independent of shells/shell_minima.py."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import numpy as np, json
from scipy.optimize import minimize, brentq
from scipy.spatial.distance import pdist
import mpmath as mp
OUT=Path(__file__).resolve().parent
N=15
I,J=np.triu_indices(N,1)
D=np.eye(N)[I]-np.eye(N)[J]
def energy(x,t):
    """Independent scalar routine with Euclidean distances from SciPy."""
    x=np.ravel(x)
    return np.dot(x,x)/2-t*np.log(-np.expm1(-t*pdist(x.reshape(-1,2),'sqeuclidean'))).sum()

def fn(x,t):
    X=x.reshape(N,2)
    d=D@X
    a=t*np.sum(d*d,axis=1)
    den=-np.expm1(-a)
    u=x@x/2-t*np.sum(np.log(den))
    fac=2*t*t*np.exp(-a)/den
    return u,(X-D.T@(fac[:,None]*d)).ravel()

def hess(x,t):
    # independent complex-step derivatives, with no subtraction of two gradients
    H=np.array([fn(x+1j*1e-22*r,t)[1].imag/1e-22 for r in np.eye(2*N)])
    assert abs(H-H.T).max()<1e-9
    return (H+H.T)/2
def polish(x,t):
    for j in range(8):
        E,g=fn(x,t)
        H=hess(x,t)
        v=(x.reshape(-1,2)@np.array([[0.,1.],[-1.,0.]])).ravel()
        v/=np.linalg.norm(v)
        if np.max(abs(g))<5e-13:break
        x=x-np.linalg.solve(H+np.outer(v,v),g)
    Q=np.linalg.qr(v[:,None],mode='complete')[0][:,1:]
    lam=np.linalg.eigvalsh(Q.T@H@Q)
    assert abs(g).max()<1e-10 and np.linalg.norm(H@v)<1e-9
    return dict(E=float(E),gradient_inf=float(abs(g).max()),lam_min=float(lam[0]),
            radii=sorted(np.linalg.norm(x.reshape(-1,2),axis=1).tolist()),xy=x.reshape(-1,2).tolist())
def pentagon(r):
    angles=np.arange(5)*2*np.pi/5
    return np.vstack([R*np.c_[np.cos(angles+a),np.sin(angles+a)] for R,a in zip(r,[0,0,np.pi/5])])
def energy80(x,t):
    with mp.workdps(80):
        t=mp.mpf(t)
        z=[mp.mpc(*p) for p in x]
        E=mp.fsum(abs(a)**2/2 for a in z)
        E-=t*mp.fsum(mp.log(-mp.expm1(-t*abs(a-b)**2)) for i,a in enumerate(z) for b in z[:i])
        return mp.nstr(E,28)
def shape(x):
    a=np.sort(np.linalg.norm(x.reshape(-1,2),axis=1))
    return '+'.join(str(len(v)) for v in np.split(a,1+np.where(np.diff(a)>.25)[0]))
def start(rng,k):
    if k==0:X=rng.normal(size=(N,2))
    elif k==1:
        theta=rng.uniform(0,2*np.pi,N)
        X=np.c_[np.cos(theta),np.sin(theta)]*np.sqrt(rng.random((N,1)))
    else:
        ns=[[1,4,10],[1,5,9],[5,10],[4,11]][k-2]
        rad=[0,.86,1.8] if len(ns)==3 else [.77,1.75]
        x=[]
        for n,r in zip(ns,rad):
            theta=rng.random()*2*np.pi+np.arange(n)*2*np.pi/n
            x.extend(r*np.c_[np.cos(theta),np.sin(theta)])
        X=np.array(x)+rng.normal(0,rng.uniform(.002,.18),size=(N,2))
    X-=X.mean(0)
    return X.ravel()*rng.uniform(4.8,7)/np.linalg.norm(X)
def run(t):
    rng=np.random.default_rng([74737291,int(10*t)])
    groups=['Gaussian','uniform disk','1+4+10','1+5+9','5+10','4+11']
    results={}
    for k,name in enumerate(groups):
        for j in range(80):
            x=start(rng,k)
            b=minimize(fn,x,args=(t,),method='BFGS',jac=True,options={'gtol':1e-8,'maxiter':700})
            assert np.max(abs(b.jac))<1e-5
            key=shape(b.x)
            if key not in results:results[key]=dict(counts={g:0 for g in groups},x=b.x,e=b.fun)
            a=results[key]
            a['counts'][name]+=1
            if b.fun<a['e']:a.update(x=b.x,e=b.fun)
    for name,a in results.items():
        a['minimum']=polish(a.pop('x'),t)
        a.pop('e')
        a['minimum']['energy80']=energy80(a['minimum']['xy'],t)
    best=min(results.values(),key=lambda a:a['minimum']['E'])['minimum']
    assert best['lam_min']>0
    tri=minimize(lambda r:energy(pentagon(r),t),np.array([.79,1.9,1.7]),method='Nelder-Mead',
                 options={'xatol':1e-12,'fatol':1e-13})
    # Simple explicit competitor specified with short decimal radii
    trial={1.5:[.773,1.869,1.729],2.:[.760,1.826,1.665],3.:[.729,1.726,1.550]}[t]
    Etrial=energy80(pentagon(trial),t)
    if t<3: assert abs(tri.fun-best['E'])<1e-10
    # Re-evaluate the 30-variable search without supplying pair forces.
    checks=[]
    pts=np.loadtxt(OUT/'fig4.csv',delimiter=',',skiprows=1)
    y=pts[pts[:,0]==t,2:]
    for key,X in [('rounded pentagons',pentagon(trial)),('Fig4',y)]:
        p=minimize(energy,(X*6/np.linalg.norm(X)).ravel(),args=(t,),method='BFGS',jac='3-point',
                   options={'gtol':1e-8,'maxiter':700})
        checks.append(dict(start=key,shape=shape(p.x),E=float(p.fun),max_abs_gradient=float(np.max(abs(p.jac)))))
    return dict(t=t,starts=480,groups=results,lowest=best['E'],
                three_radii=tri.x.tolist(),three_radii_E=tri.fun,
                explicit_radii=trial,explicit_energy=Etrial,finite_difference_checks=checks)
if __name__=='__main__':
    a=np.array([1,4*np.sin(np.pi/5)**2,4*np.sin(2*np.pi/5)**2])
    check={'N3_at_t1':np.sqrt(np.log(7)/3),'N6_at_t1':brentq(lambda r:2*sum(a/np.expm1(a*r*r))-1,.1,3)}
    rows=[]
    for t in [1.5,2.,3.]:
        r=run(t)
        print(t,r['lowest'],r['three_radii'],r['explicit_energy'],r['finite_difference_checks'],flush=True)
        for k,v in r['groups'].items():
            print(k,v['counts'],v['minimum']['energy80'],v['minimum']['lam_min'],flush=True)
        rows.append(r)
    (OUT/'search.json').write_text(json.dumps(dict(checks=check,cases=rows),indent=2))
