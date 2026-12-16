"""Reclassify the frozen N=55 shots in Supplementary Note 8.

Run with Python 3 and NumPy. Point --input at robust_{A,B,C}.npz and
robustness.json from the archived robustness tests.
"""
from __future__ import annotations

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
DEFAULT_INPUT = HERE.parents[1] / "verification" / "revision_followup"
SEED = 20261216
SIGMA = 0.15
I, J = np.triu_indices(55, 1)


def attractive(shots, temperature):
    """Classify whether the strongest canonical bond is attractive in each shot."""
    scale = 2 * np.sinh(1.0 / temperature)
    out = np.empty(len(shots), dtype=bool)
    for start in range(0, len(shots), 64):
        x = shots[start:start + 64]
        dx = x[:, :, None, 0] - x[:, None, :, 0]
        dy = x[:, :, None, 1] - x[:, None, :, 1]
        d2 = dx * dx + dy * dy
        kernel = np.exp(-d2 / scale)
        c = (np.linalg.inv(kernel) * kernel)[:, I, J]
        if not np.isfinite(c).all():
            raise FloatingPointError("non-finite bond coefficient")
        # As in v2, omit positive factors common to all bonds in a shot.
        strongest = np.argmax(np.abs(c) * np.sqrt(d2[:, I, J]), axis=1)
        out[start:start+len(x)] = c[np.arange(len(x)), strongest] > 0
    return out


def crossing(temps, p):
    """First crossing of one half by piecewise-linear interpolation as in v2."""
    for j in range(len(p) - 1):
        if p[j] != p[j+1] and (p[j] - 0.5) * (p[j+1] - 0.5) <= 0:
            f = (0.5 - p[j]) / (p[j+1] - p[j])
            return float(temps[j] + f * (temps[j+1] - temps[j]))
    raise ValueError("missing crossing")


def summarize(temps, p, base):
    i = np.argmax(np.abs(p - base))
    return dict(crossing=crossing(temps, p),
                max_abs_change=float(abs(p[i] - base[i])),
                temperature_at_max=float(temps[i]), signed_change=float(p[i] - base[i]))


def replay_v2(temps, positions):
    # Reproduce v2's RNG order exactly, including unused perturbations.
    rng = np.random.Generator(np.random.PCG64(7))
    signs = {k: np.empty(positions.shape[:3], dtype=bool)
              for k in ("base", "noise0.1", "noise0.3")}
    for t, temp in enumerate(temps):
        for r, x in enumerate(positions[t]):
            signs["base"][t, r] = attractive(x, temp)
            for s in (0.01, 0.03, 0.1, 0.3):
                z = rng.normal(scale=s, size=x.shape)
                if s in (0.1, 0.3):
                    signs[f"noise{s:g}"][t, r] = attractive(x + z, temp)
            rng.integers(55, size=len(x))
            rng.normal(scale=0.03, size=(len(x), 54, 2))
    return signs


def noise_trial(temps, positions, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    signs = np.empty(positions.shape[:3], dtype=bool)
    for t, temp in enumerate(temps):
        for r, x in enumerate(positions[t]):
            signs[t, r] = attractive(x + rng.normal(scale=SIGMA, size=x.shape), temp)
    return signs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=HERE / "imaging_noise.json")
    parser.add_argument("--signs", type=Path, default=HERE / "imaging_signs.npz")
    parser.add_argument("--repeats", type=int, default=16, help="Independent imaging draws")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two imaging trials are needed for the reported standard deviations")
    required = ["robustness.json"] + [f"robust_{r}.npz" for r in "ABC"]
    missing = [name for name in required if not (args.input / name).is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {args.input}. "
                     "See imaging/README.md for the raw inputs. To replot from "
                     "the saved classifications, use comparison/plot.py.")
    original = json.loads((args.input / "robustness.json").read_text(encoding="utf-8"))
    temps = np.array(original["temps"])
    positions, hashes = [], {}
    for label in "ABC":
        path = args.input / f"robust_{label}.npz"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as f:
            np.testing.assert_array_equal(f["temps"], temps)
            if bool(f["partial"]):
                raise ValueError(f"incomplete run {label}")
            positions.append(f["pos"])
    positions = np.stack(positions, axis=1)
    if positions.shape != (25, 3, 600, 55, 2):
        raise ValueError(f"unexpected input shape {positions.shape}")
    total = positions.shape[1] * positions.shape[2]
    results = dict(numpy=np.__version__, sha256=hashes, temperatures=temps.tolist(),
                   shots_per_run=positions.shape[2], run_order="ABC",
                   counts_layout="temperature x run", generator="PCG64", v2_seed=7,
                   sigma=SIGMA, replay={}, trials=[])
    replay = replay_v2(temps, positions)
    counts = {k: s.sum(axis=-1) for k, s in replay.items()}
    base = counts["base"].sum(axis=1) / total
    for key, c in counts.items():
        p = c.sum(axis=1) / total
        v2 = original["variants"][key]
        np.testing.assert_allclose(p, v2["P_att"], rtol=0, atol=1e-14)
        stats = summarize(temps, p, base)
        np.testing.assert_allclose(stats["crossing"], v2["T_cross"], rtol=0, atol=1e-12)
        print(key, stats, flush=True)
        results["replay"][key] = dict(**stats, counts=c.tolist())
    pooled, trials = [], []
    seeds = range(SEED, SEED + args.repeats)
    for seed in seeds:
        signs = noise_trial(temps, positions, seed)
        trials.append(signs)
        c = signs.sum(axis=-1)
        p = c.sum(axis=1) / total
        pooled.append(p)
        stats = summarize(temps, p, base)
        print(seed, stats, flush=True)
        results["trials"].append(dict(seed=seed, **stats, counts=c.tolist()))
    mean = np.mean(pooled, axis=0)
    results["averaged_curve"] = dict(**summarize(temps, mean, base), p=mean.tolist(),
                                     p_sd_across_draws=np.std(pooled, axis=0, ddof=1).tolist())
    # Varying only the measurement error cannot assess finite-ensemble uncertainty.
    spread = {}
    for key in ("crossing", "max_abs_change"):
        vals = np.array([trial[key] for trial in results["trials"]])
        spread[key] = dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                           min=float(vals.min()), max=float(vals.max()))
    results["noise_only_variation_at_fixed_shots"] = spread
    print("averaged curve", summarize(temps, mean, base), "\nnoise only", spread)
    args.output.write_text(json.dumps(results, allow_nan=False) + "\n", encoding="utf-8")
    # True denotes an attractive strongest bond. Keep the original shot order.
    np.savez_compressed(args.signs, temps=temps, seeds=np.array(seeds),
                        base=replay["base"], noise010=replay["noise0.1"],
                        noise030=replay["noise0.3"], noise015=np.stack(trials))


if __name__ == "__main__":
    main()
