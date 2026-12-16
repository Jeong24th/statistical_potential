"""Temperature-matched product-marginal control for the N=55 trapped gas.

Run python control.py followed by python refine.py. No external data required.
All distances in oscillator units. T stands for k_B T/(hbar omega).
"""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import time
import numpy as np
from scipy.integrate import cumulative_simpson

HERE = Path(__file__).resolve().parent
N = 55
TEMPS = [0.4, 0.44, 0.48, 0.52, 0.55, 0.58, 0.6, 0.62, 0.64, 0.67, 0.7, 0.75,
         0.8, 0.9, 1.0, 1.15, 1.3, 1.4, 1.45, 1.5, 1.55, 1.6, 1.7, 1.85, 2.0]
SEED = 10550023
IU = np.triu_indices(N, 1)


def occupations(T, cutoff=100):
    """Mean occupation per state, s=nx+ny=0,...,cutoff, at fixed N.

    w_i=exp[(9.5-s_i)/T] uses an arbitrary common shift for scaling.
    Ratios are invariant to this shift. e_n are coefficients of the
    product over i of (1+z w_i). For a representative i in each shell,
    combine prefix/suffix coefficients to leave state i out.
    """
    s = np.arange(cutoff + 1)
    w = np.exp((9.5 - s)/T)
    g = s + 1
    e = np.zeros(N+1)
    e[0] = 1.
    prefix = []
    for weight, count in zip(w, g):
        prefix.append(e.copy())
        for _ in range(count):
            e[1:] += weight*e[:-1]
    Z = e[N]
    post = np.zeros(N+1)
    post[0] = 1.
    occ = np.empty_like(w)
    for j in s[::-1]:
        for _ in range(g[j]-1):
            post[1:] += w[j]*post[:-1]
        occ[j] = w[j]*np.dot(prefix[j][:-1], post[-2::-1])/Z
        post[1:] += w[j]*post[:-1]
    assert abs(g@occ - N) < 1e-10 and max(occ) < 1+1e-12
    # The omitted probability of ANY higher occupancy is at most the
    # expected number above cutoff. e_{N-1}/e_N cannot increase on adding
    # states by log-concavity. Bound the geometric tail incl. degeneracy.
    q = np.exp(-1/T)
    tail = (w[-1]*q)*((cutoff+2)/(1-q)+q/(1-q)**2)*e[N-1]/Z
    return occ, tail, float(g**2 @ occ / N)


def radial_table(occ, h=0.0002, rmax=20.0):
    """Density at (r,0) times 2 pi r, using normalized 1D Hermite functions."""
    r = np.linspace(0, rmax, round(rmax/h)+1)
    psi_at_zero = np.zeros_like(occ)
    psi_at_zero[0] = np.pi**(-.25)
    for j in range(2,len(occ),2):
        psi_at_zero[j] = -np.sqrt((j-1)/j)*psi_at_zero[j-2]
    # Sum over y quantum numbers at x quantum number i.
    weights = np.correlate(occ, psi_at_zero**2, mode="full")[len(occ)-1:]
    last = np.zeros_like(r)
    current = psi_at_zero[0]*np.exp(-.5*r*r)
    density = np.zeros_like(r)
    for i, wt in enumerate(weights):
        density += wt*current**2
        last, current = current, np.sqrt(2/(i+1))*r*current - np.sqrt(i/(i+1))*last
    density *= (2*np.pi/N)*r
    cdf = cumulative_simpson(density, x=r, initial=0)
    norm = float(cdf[-1])
    m2 = float(cumulative_simpson(density*r*r, x=r)[-1])
    assert abs(norm-1) < 2e-11 and np.all(np.diff(cdf) >= 0)
    cdf /= norm
    return r, cdf, norm, m2


def sample(T, idx, shots, h=0.0002):
    occ, tail, m2 = occupations(T)
    r, cdf, norm, integ_m2 = radial_table(occ,h)
    assert abs(integ_m2-m2) < 1e-9
    rng = np.random.default_rng(np.random.SeedSequence([SEED,idx]))
    draws = rng.random((shots,N,2))
    radii = np.interp(draws[:,:,0],cdf,r)
    theta = 2.*np.pi*draws[:,:,1]
    pos = np.stack((radii*np.cos(theta),radii*np.sin(theta)),axis=-1)
    return pos, dict(m2_exact=m2, m2_sample=float(np.mean(radii**2)),
                     m2_se=float(np.std(radii**2)/np.sqrt(radii.size)),
                     norm_error=abs(norm-1), m2_error=abs(m2-integ_m2), tail_bound=tail)


def classify(P, T):
    """Compare largest positive and negative force coefficients over i<j."""
    d2 = (P[:,:,None,0]-P[:,None,:,0])**2 + (P[:,:,None,1]-P[:,None,:,1])**2
    K = np.exp(-d2/(2.*np.sinh(1./T)))
    try:
        B = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        # Some LAPACK builds may flag a numerically singular matrix.
        # Recursively isolate that draw, send it to the high-precision
        # pass and use a placeholder non-attractive count until then.
        if len(K) == 1:
            return np.array([0.0]), np.array([np.inf])
        mid = len(K)//2
        return tuple(np.concatenate(parts) for parts in
                     zip(classify(P[:mid], T), classify(P[mid:], T)))
    cond = np.linalg.norm(K,1,axis=(1,2))*np.linalg.norm(B,1,axis=(1,2))
    signed = (B*K*np.sqrt(d2))[:,IU[0],IU[1]]
    pos = signed.max(axis=1)
    neg = -signed.min(axis=1)
    gap = (pos-neg)/np.maximum(pos,neg)
    bad = ~np.isfinite(gap) | ~np.isfinite(cond)
    gap[bad] = 0.
    cond[bad] = np.inf
    return gap, cond


def screen(gap, cond):
    check = (cond > 1e15) | (np.abs(gap)<1e-16*cond)
    check[np.argmax(cond)] = True
    check[np.argmin(np.abs(gap))] = True
    return check


def trial(index, shots):
    T = TEMPS[index]
    P, tests = sample(T,index,shots)
    noise = np.random.default_rng(np.random.SeedSequence([SEED,index,1]))
    obs = P + noise.normal(0.,.15,size=P.shape)
    out = []
    for label, points in (("control",P),("control_noise",obs)):
        gap, cond = np.concatenate([np.stack(classify(points[i:i+96],T))
                                    for i in range(0,shots,96)],axis=1)
        check = screen(gap, cond)
        count = int(np.sum(gap>0))
        row = dict(T=T,shots=shots,attractive=count,P_att=count/shots,
                   median_cond1=float(np.median(cond)),max_cond1=float(np.max(cond)),
                   n_15=np.sum(cond>1e15), n_16=np.sum(cond>1e16), n_check=np.sum(check),
                   **tests)
        print(f"{label}: T={T:.2f} n={shots} p={row['P_att']:.5f} cond1 med/max={np.median(cond):.2e}/{np.max(cond):.2e} check={row['n_check']} n15={row['n_15']} n16={row['n_16']}",flush=True)
        np.savez(HERE/f"check_{label}_{index}.npz",index=np.flatnonzero(check),
                 cond=cond[check],gap=gap[check],points=points[check])
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=20000)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    t0 = time.perf_counter()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial, range(len(TEMPS)), [args.shots]*len(TEMPS)))
    for label, results in zip(("control","control_noise"),zip(*rows)):
        with open(HERE/(label+"_raw.csv"),"w",encoding="ascii",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print("elapsed", time.perf_counter()-t0)


if __name__=="__main__":
    main()
