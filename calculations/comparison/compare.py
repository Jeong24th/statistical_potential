"""Compare N=55 Fermi shots to independent samples at matched temperature.
All temperatures are k_B T/(hbar omega). Execute after the control and imaging runs.
"""
from pathlib import Path
import argparse
import hashlib
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent
B=10000
SEED=8716001

def extract(folder):
    hashes=json.loads((HERE/"long_run_inputs.json").read_text())
    signs=[]
    for filename, h in hashes.items():
        f=folder/filename
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        with np.load(f) as d:
            assert d["N"]==55 and not d["partial"]
            if signs: np.testing.assert_array_equal(d["temps"],temps)
            temps=d["temps"]
            s=d["obs"][:,:,4]
            assert np.all(abs(s)==1)
            signs.append(s>0)
    np.savez_compressed(HERE/"fermi_signs.npz",temps=temps,signs=np.stack(signs,axis=1))

def differences(indicators, ctrl, block, seed):
    """Circular blocks within each run, same blocks for all temperatures.
    Independent Bernoulli resampling for control (independent T seeds).
    Nonstudentized simultaneous band for the grid based on the sup deviation.
    """
    rng=np.random.default_rng(seed)
    nt,nr,n=indicators.shape
    assert n%block==0
    p=indicators.mean(axis=(1,2))
    q=ctrl["attractive"]/ctrl["shots"]
    np.testing.assert_allclose(q,ctrl["P_att"],atol=1e-10,rtol=0)
    delta=p-q
    boot=np.zeros((B,nt))
    for run in indicators.transpose(1,2,0):
        circ=np.vstack((np.zeros(nt),run,run[:block-1])).cumsum(axis=0)
        sums=circ[block:]-circ[:-block]
        for j in range(0,B,250):
            starts=rng.integers(0,n,(250,n//block))
            boot[j:j+250]+=sums[starts].sum(axis=1)/(n*nr)
    sim=rng.binomial(ctrl["shots"].astype(int),q,size=boot.shape)/ctrl["shots"]
    err=(boot-sim)-delta
    c=np.quantile(np.max(abs(err),axis=1),.95)
    return np.c_[ctrl["T"],p,q,delta,delta-c,delta+c],float(c)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-runs",type=Path,help="Optional mc_ensemble/out directory for re-extraction")
    args=parser.parse_args()
    if args.long_runs: extract(args.long_runs)
    f=np.load(HERE/"fermi_signs.npz")
    short=np.load(HERE.parent/"imaging"/"imaging_signs.npz")
    T=f["temps"]
    np.testing.assert_allclose(T,short["temps"],rtol=0,atol=1e-10)
    summary={"seed":SEED,"replicates":B,"primary_block":20,"detection_probability":0.95**55,
             "missed_mean":55*.05,"shots_per_1000":1000/.95**55}
    for index, (suffix,s) in enumerate([("",f["signs"]),("_noise",short["noise015"].mean(axis=0))]):
        ctrl=np.genfromtxt(HERE.parent/"control"/("control"+suffix+".csv"),
                           names=True,delimiter=",",dtype=None,encoding="utf8")
        np.testing.assert_allclose(T,ctrl["T"],rtol=0,atol=1e-10)
        assert s.shape==(25,3,3000 if index==0 else 600)
        stat={}
        for L in [20,10,50]:
            out,c=differences(s,ctrl,L,[SEED,index,L])
            stat[str(L)]={"halfwidth":c,"excludes_zero":int(np.sum(abs(out[:,3])>c))}
            if L==20:
                print(suffix, "P_F, P_iid, difference, lower, upper")
                print(np.round(out,5))
                with (HERE/("difference"+suffix+".csv")).open("w",newline="") as file:
                    w=csv.writer(file)
                    w.writerow(["T","P_F","P_ind","difference","lower95","upper95"])
                    w.writerows(out)
        print(stat)
        summary["noise" if index else "ideal"]=stat
    (HERE/"statistics.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":
    main()
