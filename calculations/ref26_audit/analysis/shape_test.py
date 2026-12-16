"""Scale-independent checks of each PDF shape against Eq.(8) and log repulsion.
The variable q has mean zero and RMS radius one. u = s*q in oscillator units.
For an exact radial optimum q^T A q = 0. The supporting-plane coefficient is
A = I - 2 L(w), w_ij = t^2 / expm1(t s^2 d_ij^2), d_ij = |q_i-q_j|.
The lower bound includes a roundoff allowance for nonzero q^T A q.
"""
from pathlib import Path
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial.distance import pdist,squareform
from search import fn,energy,polish
HERE=Path(__file__).resolve().parent
from scipy.optimize import minimize
def unit(Y):
    X=Y-Y.mean(axis=0)
    R=np.linalg.norm(X)/np.sqrt(len(X))
    return X/R,R
def lap(w):
    W=squareform(w)
    return np.diag(W.sum(axis=1))-W
def analyze(Y,t):
    q,R=unit(Y)
    N=len(q)
    I=np.eye(N)
    d2=pdist(q,"sqeuclidean")
    def mat(z):
        return I-2*lap(t*t/np.expm1(t*z*d2))
    def sig(z):return np.sum(q*(mat(z)@q))/N
    z=brentq(sig,.0001,10.,xtol=1.e-14)
    s=np.sqrt(z)
    A=mat(z)
    rho=float(np.linalg.norm(A@q)/np.sqrt(N))
    B=max(0.,-np.linalg.eigvalsh(A)[0])
    energy_star=energy(s*q,t)
    # Replace E* by E* - z <q,Aq>/2 in the bound to allow finite root precision.
    intercept=energy_star-z*np.sum(q*(A@q))/2
    assert abs(energy_star-intercept)<1.e-10
    def lower(delta):
        return intercept/(1+2*rho*delta+B*delta**2)
    AL=I-2*lap(1/((N-1)*d2))
    rhoL=np.linalg.norm(AL@q)/np.sqrt(N)
    # Also evaluate unscaled force equation using shared coefficient 2000 pi
    U0=(Y-Y.mean(axis=0))*np.sqrt(2000*np.pi/t)
    L0=I-2*lap(1/pdist(U0,'sqeuclidean'))
    rho0=np.linalg.norm(L0@U0)/np.linalg.norm(U0)
    # The energy-minimizing scale is the only possible stationary scale,
    # but the scale minimizing the force norm is a separate useful diagnostic.
    test=minimize_scalar(lambda x:np.linalg.norm(mat(x)@q)/np.sqrt(N),bounds=(.0001,10),method='bounded')
    Q=q*s
    out=dict(N=N,t=t,S=float(N*R*R),k=N*(N-1)*t/(N*R*R),rms_raw=R,best_rms=s,
             factor=s/R,energy=energy_star,relative_force=rho,relative_log=rhoL,
             relative_log_k2000pi=rho0,radial_residual=sig(z),min_relative_force_scan=test.fun,
             bound_B=B,lower_001=lower(.001),lower_005=lower(.005),lower_010=lower(.01),
             raw_to_ideal_log_scale_ratio=N*R*R*2000*np.pi/(N*(N-1)*t),
             u=Q.tolist(),negative_gradient=(-(A@Q)).tolist())
    if N==15:
        assert np.max(abs(fn(Q.ravel(),t)[1].reshape(N,2)-A@Q))<1.e-11
        # Numerically release the drawn geometry after imposing the optimum overall scale.
        p=minimize(fn,Q.ravel(),jac=True,args=(t,),method='BFGS',options=dict(gtol=1e-8))
        relax=polish(p.x,t)
        out['relaxed']=relax
        out['force_fractions_by_ring']=[]
        for sl in ([slice(0,10),slice(10,14),slice(14,15)] if t<3 else [slice(0,10),slice(10,15)]):
            out['force_fractions_by_ring'].append(float(np.linalg.norm((A@Q)[sl])**2/np.linalg.norm(A@Q)**2))
        a=next(a for a in json.loads((HERE/'search.json').read_text())['cases'] if a['t']==t)
        Etrial=float(a['explicit_energy'])
        out['gap_to_best']=energy_star-a['lowest']
        out['gap_to_trial']=energy_star-Etrial
        out['delta_crit']=brentq(lambda delta:lower(delta)-Etrial,0,.5)
    return out
if __name__=='__main__':
    data={}
    for label,stem in [('nsf',''),('arxiv','_arxiv')]:
        results=[]
        for i in (4,5):
            c=np.loadtxt(HERE/f'fig{i}{stem}.csv',delimiter=',',skiprows=1)
            for t in sorted(set(c[:,0])):
                Y=c[c[:,0]==t,2:]
                a=analyze(Y,t)
                if label=='nsf':
                    b=np.loadtxt(HERE/f'fig{i}_arxiv.csv',delimiter=',',skiprows=1)
                    a['normalized_pdf_difference']=np.linalg.norm(unit(Y)[0]-unit(b[b[:,0]==t,2:])[0])/np.sqrt(len(Y))
                results.append(a)
                print(label, {k:round(x,9) for k,x in a.items() if isinstance(x,float)})
                if 'relaxed' in a: print('released',a['relaxed']['E'],a['force_fractions_by_ring'])
        data[label]=results
    (HERE/'shape_test.json').write_text(json.dumps(data,indent=2,allow_nan=False))
