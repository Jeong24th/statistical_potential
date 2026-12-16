"""Verify all temperature-offset crossings in Table S3 and test the f=1.1 rise.

Run python -B imaging/s3_crossings.py from the calculation archive root.
Add --input inputs/short to check the raw runs and replay f=1.1.
Both modes verify the complete result against s3_crossings.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
FACTORS = {"f08": 0.8, "f09": 0.9, "f11": 1.1, "f12": 1.2}
RUNS = "ABC"
N = 600
TOTAL = N * len(RUNS)
SEED = 20261217
REPS = 20000
LENGTHS = (10, 20, 50)
HASHES = {
    "robust_A.npz": "eb7e6cfd397d06e0948ca88a2b3f4c2b874597471f13ad51db5a3dec547fa58e",
    "robust_B.npz": "ef1fab36d736aee63dfb3fa20108c8ed83dfc94bec995c71afed949b29709029",
    "robust_C.npz": "8a153f28f287876caef3fc4abd0d8202ded475add11be56fbee3a4e70e9572af",
}


def reclassify(folder, temps):
    """Return Boolean signs indexed by temperature, run and stored shot."""
    signs = np.empty((len(temps), len(RUNS), N), bool)
    i, j = np.triu_indices(55, 1)
    for run, label in enumerate(RUNS):
        path = folder / f"robust_{label}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        with np.load(path, allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["temps"], temps)
            positions = raw["pos"]
            if bool(raw["partial"]) or positions.shape != (len(temps), N, 55, 2):
                raise ValueError(f"incomplete or unexpected run {label}")
        for t, tau in enumerate(temps):
            for start in range(0, N, 100):
                batch = slice(start, start + 100)
                x = positions[t, batch]
                d = x[:, :, None, :] - x[:, None, :, :]
                r2 = np.einsum("bijk,bijk->bij", d, d)
                r = np.sqrt(r2[:, i, j])
                kernel = np.exp(-r2 / (2 * np.sinh(1 / (1.1 * tau))))
                inverse = np.linalg.solve(kernel, np.broadcast_to(np.eye(55), kernel.shape))
                # Common positive factors cancel in the strongest-bond comparison.
                bonds = (kernel * inverse)[:, i, j] * r
                if not np.isfinite(bonds).all():
                    raise FloatingPointError("nonfinite bond")
                strongest = np.abs(bonds).argmax(axis=1)
                signs[t, run, batch] = bonds[np.arange(len(x)), strongest] > 0
        print(f"Reclassified run {label}", flush=True)
    return signs


def roots(temps, counts, n):
    """Enumerate half-height intersections, including isolated exact hits once."""
    z = 2 * counts - n
    out = []
    for i, a in enumerate(z):
        if a == 0:
            if i == 0 or i == len(z) - 1 or z[i-1] == 0 or z[i+1] == 0:
                raise ValueError("unexpected endpoint hit or half-height plateau")
            x = temps[i]
            direction = "up" if z[i+1] > 0 else "down"
            if z[i-1] * z[i+1] > 0:
                direction = "touch"
        elif i + 1 < len(z) and a * z[i+1] < 0:
            x = temps[i] + a * (temps[i+1] - temps[i]) / (a - z[i+1])
            direction = "down" if a > 0 else "up"
        else:
            continue
        out.append(dict(tau=float(x), orientation=direction))
    return out


def resample(signs, rng, length):
    """Sample circular blocks independently by run, paired across factors and temperatures."""
    ntemps = len(signs["base"])
    samples = np.zeros((REPS, 2 * ntemps), dtype=np.int32)
    for r in range(len(RUNS)):
        pair = np.vstack([signs[key][:, r, :] for key in ("f11", "base")])
        # Prefix sums on a doubled sequence give every possible circular block.
        cumulative = np.cumsum(np.tile(pair.T, (2, 1)), axis=0, dtype=np.int32)
        cumulative = np.pad(cumulative, ((1, 0), (0, 0)))
        blocks = cumulative[length:N+length] - cumulative[:N]
        for start in range(0, REPS, 500):
            idx = rng.integers(N, size=(500, N // length))
            samples[start:start+500] += blocks[idx].sum(axis=1, dtype=np.int32)
    return samples[:, :ntemps], samples[:, ntemps:]


def extreme_roots(temps, y):
    """First and last intersections, allowing ties at half-height in resamples."""
    z = y - TOTAL // 2
    if np.any(z[:, 0] <= 0) or np.any(z[:, -1] >= 0):
        raise ValueError("unexpected endpoint signs in bootstrap")

    def interpolate(i):
        a, b = z[np.arange(len(z)), i], z[np.arange(len(z)), i+1]
        return temps[i] + (temps[i+1] - temps[i]) * a / (a - b)

    first = np.argmax(z <= 0, axis=1) - 1
    last = len(temps) - 1 - np.argmax((z >= 0)[:, ::-1], axis=1)
    return interpolate(first), interpolate(last)


def ci(x):
    return np.quantile(x, [.025, .975]).tolist()


def bootstrap(temps, signs):
    rng = np.random.Generator(np.random.PCG64(SEED))
    nodes = [int(np.flatnonzero(temps == t)[0]) for t in (.55, .58, .60, .62)]
    a, b, c, d = nodes
    observed = signs["f11"].sum(axis=(1, 2))
    delta = np.diff(observed) / TOTAL
    result = dict(seed=SEED, generator="PCG64", reps_per_length=REPS, lengths=list(LENGTHS),
                  adjacent_differences=delta.tolist(), intervals={})
    for length in LENGTHS:
        y, base = resample(signs, rng, length)
        first, last = extreme_roots(temps, y)
        first0, last0 = extreme_roots(temps, base)
        # The upturn was selected retrospectively. Use all 24 adjacent contrasts
        # for a centered, unstudentized simultaneous 95% band at f=1.1.
        errors = np.diff(y - observed, axis=1) / TOTAL
        width = float(np.quantile(np.abs(errors).max(axis=1), .95))
        band = np.column_stack((delta - width, delta + width))
        z = y - TOTAL // 2
        same = (z[:, a] > 0) & (z[:, b] < 0) & (z[:, c] > 0) & (z[:, d] < 0)
        result["intervals"][str(length)] = dict(
            simultaneous_half_width=width,
            simultaneous_band=band.tolist(),
            simultaneous_interval_for_upturn_over_24_adjacent_differences=band[b].tolist(),
            contrast_060_minus_058=ci((y[:, c] - y[:, b]) / TOTAL),
            node_intervals={str(float(temps[i])): ci(y[:, i] / TOTAL) for i in nodes},
            strict_alternation_at_same_four_nodes=float(same.mean()),
            f11_true_first=ci(first), f11_true_last=ci(last),
            f11_assigned_first=ci(1.1 * first), f11_assigned_last=ci(1.1 * last),
            paired_first_shift_assigned_percentiles=ci(1.1 * first - first0),
            paired_last_shift_assigned_percentiles=ci(1.1 * last - last0))
    return result


def baseline_check(temps, original):
    """Reproduce the original 2000 draws per block length for the short baseline."""
    rng = np.random.Generator(np.random.PCG64(834753))
    result = {}
    for length in LENGTHS:
        # Preserve the original order: replicate, run, then block start.
        starts = rng.integers(N, size=(2000, len(RUNS), N // length))
        counts = np.zeros((2000, len(temps)), dtype=np.int32)
        for run in range(len(RUNS)):
            x = original[:, run, :].T
            pref = np.pad(np.cumsum(np.tile(x, (2, 1)), axis=0, dtype=np.int32),
                          ((1, 0), (0, 0)))
            blocks = pref[length:N+length] - pref[:N]
            counts += blocks[starts[:, run]].sum(axis=1, dtype=np.int32)
        first, last = extreme_roots(temps, counts)
        result[str(length)] = dict(first=ci(first), last=ci(last),
                                   distinct_endpoints=int(np.count_nonzero(last-first > 1e-12)))
    return dict(reps_per_length=2000, seed=834753, intervals=result)


def analyze(temps, signs, archived):
    counts = {key: x.sum(axis=(1, 2)) for key, x in signs.items()}
    counts.update(archived)
    base = counts["base"]
    q = roots(temps, base, TOTAL)[0]["tau"]
    calibration = {}
    for key, factor in FACTORS.items():
        hits = roots(temps, counts[key], TOTAL)
        for hit in hits:
            x = hit["tau"]
            hit.update(assigned=x * factor, shift_true=x-q, shift_assigned=x*factor-q)
        calibration[f"Tx{factor}"] = hits
    others = [hit["assigned"] for k, hits in calibration.items() if k != "Tx1.1" for hit in hits]
    for hit in calibration["Tx1.1"]:
        values = others + [hit["assigned"]]
        hit["range_over_four_offsets"] = [min(values), max(values)]
    f11 = counts["f11"]
    per_run = signs["f11"].sum(axis=2).T
    b, c = [np.flatnonzero(temps == t)[0] for t in (.58, .60)]
    return dict(
        input_hashes=HASHES, n_per_run=N, run_order=RUNS, true_tau=temps.tolist(),
        archived_counts={k: v.tolist() for k, v in archived.items()},
        baseline=q, baseline_counts=base.tolist(), f11_counts=f11.tolist(),
        f11_counts_per_run=per_run.tolist(), calibration=calibration,
        f11_by_run={k: roots(temps, y, N) for k, y in zip(RUNS, per_run)},
        f11_leave_out_run={k: roots(temps, f11-y, TOTAL-N) for k, y in zip(RUNS, per_run)},
        max_abs_delta_p=float(np.abs(f11 - base).max() / TOTAL),
        max_abs_delta_p_by_factor={key: float(abs(y-base).max()/TOTAL) for key, y in counts.items()},
        contrast_060_minus_058=float((f11[c] - f11[b]) / TOTAL),
        baseline_bootstrap=baseline_check(temps, signs["base"]),
        bootstrap=bootstrap(temps, signs))


def load_signs():
    with np.load(HERE / "imaging_signs.npz", allow_pickle=False) as source:
        temps = source["temps"]
        signs = {"base": source["base"]}
    if temps.shape != (25,) or not np.all(np.diff(temps) > 0):
        raise ValueError("invalid temperature grid")
    with np.load(HERE / "s3_f11_signs.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(source["temps"], temps)
        signs["f11"] = source["f11"]
        # The other offsets use the original pooled P_att from robustness.json,
        # rounded back to integer counts. Only f=1.1 is reclassified here.
        archived = {k: source["counts_" + k] for k in FACTORS if k != "f11"}
    for key, x in signs.items():
        if x.shape != (len(temps), len(RUNS), N) or x.dtype != np.bool_:
            raise ValueError(f"invalid sign data for {key}")
    return temps, signs, archived


def check_cold_shot(folder):
    """Check the disputed binary64 classification separately using 210 fractional bits."""
    import sys
    sys.path.insert(0, str(HERE.parent / "control"))
    from refine import gap_fixed
    with np.load(folder / "robust_C.npz", allow_pickle=False) as src:
        if src["temps"][1] != .44:
            raise ValueError("unexpected temperature")
        gap = gap_fixed(src["pos"][1, 52], .352, bits=210)
    if not gap < 0:
        raise ArithmeticError("unexpected sign in the cold-shot check")
    print("Run C, index 52 at tau=0.44, f=0.8: repulsive at high precision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="directory with archived short runs")
    args = parser.parse_args()
    temps, signs, archived = load_signs()
    if args.input:
        replay = reclassify(args.input, temps)
        np.testing.assert_array_equal(replay, signs["f11"])
        check_cold_shot(args.input)
        source = json.loads((args.input / "robustness.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(source["temps"], temps)
        for key, factor in {**FACTORS, "base": 1.0}.items():
            variant = "base" if key == "base" else f"Tx{factor}"
            p = source["variants"][variant]["P_att"]
            y = archived[key] if key in archived else signs[key].sum(axis=(1, 2))
            np.testing.assert_allclose(y / TOTAL, p, rtol=0, atol=1e-14)
    result = analyze(temps, signs, archived)
    expected = json.loads((HERE / "s3_crossings.json").read_text(encoding="utf-8"))
    np.testing.assert_equal(result, expected)
    for key, hits in result["calibration"].items():
        for hit in hits:
            print(key, hit["orientation"], f"true {hit['tau']:.6f}, assigned {hit['assigned']:.6f}")
    for length, summary in result["bootstrap"]["intervals"].items():
        print("L", length, "pointwise", summary["contrast_060_minus_058"],
              "simultaneous", summary["simultaneous_interval_for_upturn_over_24_adjacent_differences"])
    print("Verified s3_crossings.json")


if __name__ == "__main__":
    main()
