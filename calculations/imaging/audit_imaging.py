"""Audit the sign of each strongest bond in the 16 noisy N=55 trials.

Run after imaging_noise.py with the same input folder. Uses the identical
conditioning and tie criteria as ../control/control.py, pooled over all
realizations at each temperature. Existing sign arrays are never modified.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "control"))
from control import classify, TEMPS
from refine import gap_fixed
from imaging_noise import DEFAULT_INPUT, SIGMA
import numpy as np


def audit(t, noisy, expected):
    temp = TEMPS[t]
    pts = noisy.reshape(-1, 55, 2)
    signs = expected.ravel()
    gap, cond = np.concatenate([np.stack(classify(pts[i:i+96], temp))
                                for i in range(0, len(pts), 96)], axis=1)
    if not (np.all(np.isfinite(gap)) and np.all(np.isfinite(cond))):
        raise FloatingPointError("nonfinite classifier result")
    check = (cond > 1e15) | (np.abs(gap) < 1e-16 * cond)
    check[np.argmax(cond)] = True
    check[np.argmin(abs(gap))] = True
    # This also detects any differences between the two double-precision
    # implementations (e.g. a tie between opposite signs).
    disagree = (gap > 0) != signs
    check |= disagree
    flagged = np.flatnonzero(check)
    high = np.array([gap_fixed(p, temp, bits=210) for p in pts[flagged]])
    if np.any(high == 0):
        raise ArithmeticError("unresolved tie")
    changes = []
    for j in np.flatnonzero((high > 0) != signs[flagged]):
        i = flagged[j]
        trial, run, shot = (int(k) for k in np.unravel_index(i, expected.shape))
        changes.append(dict(index=[trial, t, run, shot], corrected=bool(high[j] > 0),
                            cond1=float(cond[i]), gap64=float(gap[i]), gap210=float(high[j])))
    row = dict(T=temp, n=len(pts), max_cond1=float(cond.max()),
               n_15=int(sum(cond > 1e15)), n_16=int(sum(cond > 1e16)),
               n_disagree_float64=int(sum(disagree)), checked=len(flagged),
               smallest_checked_abs_gap210=float(np.min(abs(high))), changed=len(changes))
    print(row, changes, flush=True)
    return row, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    summary = json.loads((HERE / "imaging_noise.json").read_text(encoding="utf-8"))
    with np.load(HERE / "imaging_signs.npz") as f:
        np.testing.assert_array_equal(f["temps"], TEMPS)
        np.testing.assert_array_equal(f["seeds"], [v["seed"] for v in summary["trials"]])
        seeds, saved = f["seeds"], f["noise015"]
    positions = []
    for label in "ABC":
        src = args.input / f"robust_{label}.npz"
        if hashlib.sha256(src.read_bytes()).hexdigest() != summary["sha256"][src.name]:
            raise ValueError(f"shot file differs from reference for run {label}")
        with np.load(src) as f:
            positions.append(f["pos"])
    positions = np.stack(positions, axis=1)
    rngs = [np.random.Generator(np.random.PCG64(s)) for s in seeds]
    rows, changes = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for t, x in enumerate(positions):
            # One C-contiguous draw for runs A,B,C in their original order.
            noisy = np.stack([x + rng.normal(scale=SIGMA, size=x.shape) for rng in rngs])
            pending.append(pool.submit(audit, t, noisy, saved[:, t]))
            if len(pending) >= args.workers + 1:
                row, changed = pending.pop(0).result()
                rows.append(row)
                changes.extend(changed)
        for job in pending:
            row, changed = job.result()
            rows.append(row)
            changes.extend(changed)
    out = dict(index_order="trial, temperature, run, shot (zero based)",
               sigma=SIGMA, bits=210, total=sum(r["n"] for r in rows),
               checked=sum(r["checked"] for r in rows),
               max_cond1=max(r["max_cond1"] for r in rows),
               changes=changes, temperatures=rows)
    (HERE / "imaging_audit.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print("checked", out["checked"], "of", out["total"], "changed", len(changes))


if __name__ == "__main__":
    main()
