"""Convergence and moment checks. Run after control.py and refine.py."""
from control import HERE, N, TEMPS, occupations, radial_table
import numpy as np
import csv,json


def verify_radial(T):
    occ, tail, m2 = occupations(T)
    r, F, norm, m2_int = radial_table(occ)
    # Independently double the grid resolution, extend rmax and add shells.
    occ2, _, m22 = occupations(T,cutoff=120)
    r2, G, _, _ = radial_table(occ2,h=.0001,rmax=22)
    dKS = np.max(np.abs(G-np.interp(r2,r,F)))
    return dict(max_cdf_change=dKS,tail_bound=tail,norm_error=abs(norm-1),
                m2_error=abs(m2_int-m2),m2_shell_change=abs(m22-m2),
                total_occupation_error=abs(np.arange(1,len(occ)+1)@occ-N))


def crossings(T,p):
    """Every sign-changing interval for linear interpolation, no monotonicity fit."""
    x = []
    for t0,t1,p0,p1 in zip(T,T[1:],p,p[1:]):
        if p0 == 0.5: x.append(t0)
        if (p0-.5)*(p1-.5)<0:
            x.append(t0+(.5-p0)*(t1-t0)/(p1-p0))
    if p[-1] == .5: x.append(T[-1])
    return x


def summarize(label):
    with open(HERE/(label+".csv"),encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    values = lambda k: np.array([float(row[k]) for row in rows])
    assert np.all(values("T")==TEMPS)
    assert np.all(values("attractive")/values("shots")==values("P_att"))
    return dict(shots=int(sum(values("shots"))),
                n_check=int(sum(values("n_check"))),
                n_changed=int(sum(values("changed"))),
                n_mp_checks=int(sum(values("mp_checks"))),
                max_mp_error=max(values("max_mp_error")),
                max_cond1=max(values("max_cond1")),
                max_abs_z_m2=max(abs((values("m2_sample")-values("m2_exact"))/values("m2_se"))),
                crossings=crossings(TEMPS,values("P_att")))


if __name__=="__main__":
    tab = [verify_radial(t) for t in TEMPS]
    summary = dict(max_over_temperatures={k:max(row[k] for row in tab) for k in tab[0]})
    for label in ("control","control_noise"):
        summary[label] = summarize(label)
    text = json.dumps(summary,indent=2,allow_nan=False)
    print(text)
    (HERE/"validation.json").write_text(text+"\n",encoding="ascii")
