"""Reconstruct the binary64 control classifications used for Fig. S21.

Run after controls_input.py. The first axis is clean, then noisy. The pair
codes, signed gaps and condition estimates are from the initial inversion.
Only 'corrected' incorporates the archived refinement of the signs.
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
from layout import WORK as HERE, CALCULATIONS
DATA = HERE / "data"
CONTROL = CALCULATIONS / "control"
sys.path.insert(0, str(CONTROL))
import numpy as np
from control import IU, N, TEMPS, screen
from refine import gap_fixed

LABELS = ("control", "control_noise")
SHOTS = 20_000
CODES = (N * IU[0] + IU[1]).astype(np.uint16)


def classify(P, T):
    """control.classify arithmetic with an extra upper-triangle pair index."""
    d2 = (P[:,:,None,0]-P[:,None,:,0])**2 + (P[:,:,None,1]-P[:,None,:,1])**2
    K = np.exp(-d2/(2.*np.sinh(1./T)))
    try:
        B = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        if len(K) == 1:
            raise RuntimeError("Singular binary64 inverse has no strongest pair")
        mid = len(K)//2
        return tuple(np.concatenate(parts) for parts in
                     zip(classify(P[:mid], T), classify(P[mid:], T)))
    cond = np.linalg.norm(K,1,axis=(1,2))*np.linalg.norm(B,1,axis=(1,2))
    signed = (B*K*np.sqrt(d2))[:,IU[0],IU[1]]
    pos = signed.max(axis=1)
    neg = -signed.min(axis=1)
    gap = (pos-neg)/np.maximum(pos,neg)
    if not np.all(np.isfinite(cond) & np.isfinite(gap)):
        raise FloatingPointError("Nonfinite binary64 diagnostic")
    winner = np.argmax(np.abs(signed), axis=1)
    np.testing.assert_array_equal(signed[np.arange(len(P)), winner] > 0, gap > 0)
    return CODES[winner], gap, cond


def cell(args):
    label, index, row = args
    t = TEMPS[index]
    if float(row["T"]) != t or int(row["shots"]) != SHOTS:
        raise ValueError(f"Unexpected sample size or temperature at {label} {index}")
    x = np.memmap(DATA / (label + ".bin"), mode="r", dtype="<f8",
                  shape=(len(TEMPS), SHOTS, N, 2))[index]
    pair, gap, cond = (np.concatenate(parts) for parts in zip(*(
        classify(x[i:i+96], t) for i in range(0, SHOTS, 96))))
    check = screen(gap, cond)
    raw = gap > 0
    changed = np.array(row["changed_indices"].split(), dtype=int)
    np.testing.assert_equal(len(np.unique(changed)), int(row["changed"]))
    corrected = raw.copy()
    corrected[changed] ^= True
    diagnostics = dict(n_check=check.sum(), n_15=(cond > 1e15).sum(), n_16=(cond > 1e16).sum(),
                       median_cond1=np.median(cond), max_cond1=np.max(cond))
    differences = [key for key, val in diagnostics.items() if val != float(row[key])]
    if (differences or not check[changed].all()
            or raw.sum() != int(row["attractive"])-int(row["delta"])
            or corrected.sum() != int(row["attractive"])):
        # LAPACK and vectorized elementary functions can vary across hosts.
        # Never transfer sign flips blindly to a different binary64 baseline.
        print(f"{label} T={t}: platform discrepancy {differences}, recomputing screen", flush=True)
        for i in np.union1d(np.flatnonzero(check), changed):
            corrected[i] = gap_fixed(x[i], t) > 0
    else:
        for i in changed:
            np.testing.assert_equal(bool(corrected[i]), gap_fixed(x[i], t) > 0)
    np.testing.assert_equal(int(corrected.sum()), int(row["attractive"]))
    np.testing.assert_equal(float(corrected.mean()), float(row["P_att"]))
    actual_changes = np.flatnonzero(corrected != raw)
    print(f"{label} T={t}: raw={raw.sum()}, screened={check.sum()}, "
          f"changes={actual_changes.tolist()}, final={corrected.sum()}", flush=True)
    return pair, raw, check, corrected, cond, gap


def main():
    tables = []
    for label in LABELS:
        with (CONTROL / (label + ".csv")).open(encoding="ascii") as fp:
            tables.append(list(csv.DictReader(fp)))
    tasks = [(label, i, table[i]) for i in range(len(TEMPS)) for label, table in zip(LABELS, tables)]
    with ProcessPoolExecutor(max_workers=min(2, int(os.environ.get("S21_WORKERS", 2)))) as pool:
        rows = list(pool.map(cell, tasks))
    keys = ("pair", "attractive", "screen", "corrected", "condition", "gap")
    result = {k: np.stack(parts).reshape(len(TEMPS), 2, SHOTS).transpose(1, 0, 2).copy()
              for k, parts in zip(keys, zip(*rows))}
    clean, noisy = result["corrected"]
    with (CALCULATIONS / "comparison/control_pairs.csv").open(encoding="ascii") as fp:
        joint = list(csv.DictReader(fp))
    np.testing.assert_array_equal([float(r["T"]) for r in joint], TEMPS)
    for codes, row in zip(2*clean + noisy, joint):
        np.testing.assert_array_equal(np.bincount(codes, minlength=4),
                                      [int(row[k]) for k in ("n00", "n01", "n10", "n11")])
    for key, a in (("screened", result["screen"]),
                   ("changed", result["attractive"] ^ result["corrected"])):
        print(key, a.sum(axis=(1, 2)))
    np.savez_compressed(HERE / "baseline.npz", **result)


if __name__ == "__main__":
    main()
