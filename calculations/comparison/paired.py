"""Paired comparison of the same configurations before and after imaging noise.

Reproduce Fig. S21(b,c) from the saved gas signs and paired control counts.
Use --rebuild-controls to regenerate the control pairs from their seeds.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "control"))
import numpy as np

SEED = 8716001
B = 10000
PRIMARY = 20
NCTRL = 20000
COUNTS = HERE / "control_pairs.csv"
COLUMNS = ["T", "n00", "n01", "n10", "n11"]


def simulate_pair(j):
    """Recreate both classifications, including high-precision corrections."""
    import control
    from refine import gap_fixed

    t = control.TEMPS[j]
    x, _ = control.sample(t, j, NCTRL)
    rng = np.random.default_rng(np.random.SeedSequence([control.SEED, j, 1]))
    signs = []
    for points in (x, x + rng.normal(0., 0.15, size=x.shape)):
        gap, cond = np.concatenate([np.stack(control.classify(points[i:i+96], t))
                                    for i in range(0, NCTRL, 96)], axis=1)
        for k in np.flatnonzero(control.screen(gap, cond)):
            gap[k] = gap_fixed(points[k], t)
        signs.append((gap > 0).astype(int))
    return np.bincount(2*signs[0] + signs[1], minlength=4)


def validate_pairs(t, counts):
    assert counts.shape == (25, 4) and np.all(counts >= 0)
    assert np.all(counts.sum(axis=1) == NCTRL)
    for name, columns in (("control.csv", [2, 3]), ("control_noise.csv", [1, 3])):
        data = np.genfromtxt(HERE.parent/"control"/name, delimiter=",", names=True,
                             dtype=None, encoding="utf8")
        np.testing.assert_array_equal(t, data["T"])
        assert np.all(data["shots"] == NCTRL)
        np.testing.assert_array_equal(counts[:, columns].sum(axis=1), data["attractive"])


def bootstrap(gas, counts, estimates, block):
    """Circular gas blocks and joint control counts. One 25-point band per curve."""
    nt, nr, n, nc = gas.shape
    assert nc == 2 and n % block == 0
    rng = np.random.default_rng([SEED, 2, block])
    resampled = np.zeros((B, nt, 2))
    for run in gas.transpose(1, 2, 0, 3):
        prefix = np.concatenate((np.zeros((1, nt, 2)), run, run[:block-1])).cumsum(axis=0)
        sums = prefix[block:] - prefix[:-block]
        for i in range(0, B, 250):
            # The indices are shared across temperatures and noise conditions.
            start = rng.integers(n, size=(250, n//block))
            resampled[i:i+250] += sums[start].sum(axis=1)/(nr*n)
    for j, row in enumerate(counts):
        joint = rng.multinomial(NCTRL, row/NCTRL, size=B)
        resampled[:, j, 0] -= (joint[:, 2] + joint[:, 3])/NCTRL
        resampled[:, j, 1] -= (joint[:, 1] + joint[:, 3])/NCTRL
    err = resampled - estimates[:, :2]
    # Subtract within each replicate before taking the maximum over temperature.
    errors = [err[:, :, 0], err[:, :, 1], err[:, :, 1] - err[:, :, 0]]
    return np.array([np.quantile(np.max(np.abs(e), axis=1), .95) for e in errors])


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-controls", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with np.load(HERE.parent/"imaging/imaging_signs.npz") as f:
        t = f["temps"]
        assert f["noise015"].shape == (16, 25, 3, 600)
        gas = np.stack([f["base"], f["noise015"].mean(axis=0)], axis=-1)
    if args.rebuild_controls:
        if args.workers == 1:
            counts = np.array(list(map(simulate_pair, range(len(t)))))
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(args.workers) as pool:
                counts = np.array(list(pool.map(simulate_pair, range(len(t)))))
        validate_pairs(t, counts)
        write_table(COUNTS, COLUMNS, ((x, *row) for x, row in zip(t, counts)))
    else:
        data = np.genfromtxt(COUNTS, delimiter=",", names=True, dtype=None, encoding="utf8")
        assert list(data.dtype.names) == COLUMNS
        np.testing.assert_array_equal(data["T"], t)
        counts = np.column_stack([data[k] for k in COLUMNS[1:]])
        validate_pairs(t, counts)
    p = gas.mean(axis=(1, 2))
    q = np.column_stack([counts[:, 2]+counts[:, 3], counts[:, 1]+counts[:, 3]])/NCTRL
    d = p-q
    estimates = np.column_stack([d, d[:, 1]-d[:, 0]])
    names = ("D0", "D015", "change")
    summary = dict(seed=SEED, stream=2, replicates=B, primary_block=PRIMARY,
                   sigma_a0=0.15, gas_shots=1800, gas_noise_draws=16,
                   control_shots=NCTRL, control_noise_draws=1, blocks={})
    for block in (PRIMARY, 10, 50):
        w = bootstrap(gas, counts, estimates, block)
        stats = {}
        for k, name in enumerate(names):
            outside = t[np.abs(estimates[:, k]) > w[k]]
            stats[name] = dict(halfwidth=float(w[k]), excludes_zero=len(outside),
                               temperatures_excluding_zero=outside.tolist())
        summary["blocks"][str(block)] = stats
        print("block", block, "half-widths", w, "change intervals excluding zero", stats["change"]["excludes_zero"])
        if block == PRIMARY:
            primary = w
    fields = ["T", "F0", "F015", "ind0", "ind015"]
    table = [t, *p.T, *q.T]
    for y, w, key in zip(estimates.T, primary, names):
        fields.extend([key, key+"_lo", key+"_hi"])
        table.extend([y, y-w, y+w])
    write_table(HERE/"paired.csv", fields, zip(*table))
    (HERE/"paired_statistics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
