"""Recheck ill-conditioned matrices and near ties using high-precision Cholesky."""
from control import HERE,N,TEMPS
import numpy as np
import math
from decimal import Decimal,localcontext


def gap_fixed(P,T,bits=210):
    """All arithmetic, including Gaussian entries, uses fixed-point integers.

    One unit is Q=2**bits. Truncation in each product, quotient or
    square root has absolute error below 1/Q. The exponential uses
    range reduction by 4096 followed by the Taylor series and 12
    squarings. 210 fractional bits give ~63 decimal places before
    roundoff accumulation and conditioning losses.
    """
    Q = 1<<bits
    with localcontext() as ctx:
        ctx.prec = math.ceil(bits*math.log10(2))+10
        u = 1/Decimal(str(T))
        inv = int(Q/(u.exp()-(-u).exp()))
    xy = [(int(x*Q),int(y*Q)) for x,y in P.tolist()]
    def exp_neg(z):
        z >>= 12
        assert 0 <= z < Q
        term = a = Q
        k = 1
        while term:
            term = ((term*z)>>bits)//k
            if k%2: a -= term
            else: a += term
            k += 1
        for _ in range(12):
            a = (a*a)>>bits
        return a
    # K = L L^t. Retain K_ij r_ij simultaneously.
    L, scales = [],[]
    for i,(x,y) in enumerate(xy):
        l,sc = [],[]
        for j in range(i):
            u,v = xy[j]
            d2 = ((x-u)**2+(y-v)**2)>>bits
            kij = exp_neg((d2*inv)>>bits)
            sc.append((kij*math.isqrt(d2<<bits))>>bits)
            z = (kij<<bits) - sum(map(int.__mul__,l,L[j]))
            l.append(z//L[j][j])
        l.append(math.isqrt((Q<<bits)-sum(map(int.__mul__,l,l))))
        L.append(l)
        scales.append(sc)
    # Column j of L^{-1} with the initial j zeros omitted.
    columns = []
    for j in range(N):
        c = [(Q<<bits)//L[j][j]]
        for i in range(j+1,N):
            c.append(-sum(map(int.__mul__,L[i][j:],c))//L[i][i])
        columns.append(c)
    best_a = best_r = 0
    for i in range(1,N):
        for j in range(i):
            bij = sum(map(int.__mul__,columns[i],columns[j][i-j:]))>>bits
            score = bij*scales[i][j]
            if score > best_a: best_a = score
            if -score > best_r: best_r = -score
    return (best_a-best_r)/max(best_a,best_r)


def gap_mp(P,T,dps=70):
    """Independent implementation via mpmath's generic matrix inverse."""
    import mpmath as mp
    with mp.workdps(dps):
        points = [(mp.mpf(x),mp.mpf(y)) for x,y in P.tolist()]
        beta = mp.sinh(1/mp.mpf(str(T)))
        K = mp.eye(N)
        pairs = []
        for i,(x,y) in enumerate(points):
            for j in range(i):
                u,v = points[j]
                d2 = (x-u)**2+(y-v)**2
                K[i,j] = K[j,i] = mp.exp(-d2/(2*beta))
                pairs.append((i,j,mp.sqrt(d2)*K[i,j]))
        B = K**(-1)
        signed = [B[i,j]*a for i,j,a in pairs]
        ma, mr = max(signed), -min(signed)
        return float((ma-mr)/max(ma,mr))

def rerun(args):
    label, index = args
    T = TEMPS[index]
    with np.load(HERE/f"check_{label}_{index}.npz") as d:
        gap, cond, pts, idx = d["gap"], d["cond"], d["points"], d["index"]
    out = np.array([gap_fixed(P,T) for P in pts])
    changed = (out>0)!=(gap>0)
    delta = int(np.count_nonzero(out>0)-np.count_nonzero(gap>0))
    checks = []
    if index in (0,1,2):
        for j in np.unique([np.argmax(cond),np.argmin(np.abs(out))]):
            err = abs(gap_mp(pts[j],T)-out[j])
            assert err < 1.e-13
            checks.append(err)
    print(f"{label} T={T}, corrected {sum(changed)} of {len(gap)} checks; delta={delta}, min_gap={np.min(abs(out)):.3g}",flush=True)
    return dict(delta=delta, changed=int(sum(changed)), closest=float(np.min(np.abs(out))),
                mp_checks=len(checks), max_mp_error=max(checks,default=0),
                changed_indices=" ".join(map(str,idx[changed])))


def main():
    import csv
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    labels = ("control","control_noise")
    tasks = [(name,i) for i in range(len(TEMPS)) for name in labels]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(tasks, pool.map(rerun,tasks)))
    for label in labels:
        with open(HERE/(label+"_raw.csv"),encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        for i,row in enumerate(rows):
            vals = results[label,i]
            row["attractive"] = int(row["attractive"])+vals["delta"]
            row["P_att"] = row["attractive"]/int(row["shots"])
            row.update(vals)
        with open(HERE/(label+".csv"),"w",encoding="ascii",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
