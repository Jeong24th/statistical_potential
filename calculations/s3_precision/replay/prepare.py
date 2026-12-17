"""Run via replay_all.py. Reconstruct all Table S3 inputs and their binary64 strongest bonds.

Run with Python 3.11 or later and NumPy.  The data/ files are scratch data that can be
recreated with --inputs-only.  Each .bin is a C-contiguous array of <f8,
indexed by temperature, shot (A then B then C), particle, coordinate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SHORT = DATA / "archive" / "inputs" / "short"
IMAGING = DATA / "archive" / "imaging"
# replay_all.py stages the verified input files under the new work directory.
SIGMA = (0.01, 0.03, 0.1, 0.3)
FACTORS = (0.9, 1.1, 0.8, 1.2)
SEEDS = range(20261216, 20261232)


def metadata():
    raw = json.loads((SHORT / "robustness.json").read_text(encoding="utf-8"))
    noisy = json.loads((IMAGING / "imaging_noise.json").read_text(encoding="utf-8"))
    temps = np.array(raw["temps"], dtype=np.float64)
    np.testing.assert_array_equal(temps, noisy["temperatures"])
    np.testing.assert_array_equal([d["seed"] for d in noisy["trials"]], list(SEEDS))
    if (temps.shape != (25,) or noisy["generator"] != "PCG64"
            or noisy["sigma"] != .15 or noisy["v2_seed"] != 7):
        raise ValueError("unexpected source grid or noise settings")
    variants = ["base", *(f"noise{s:g}" for s in SIGMA), *(f"Tx{f:g}" for f in FACTORS),
                "missed1", "missed1_noise0.03"]
    if list(raw["variants"]) != variants:
        raise ValueError("unexpected robustness variants or order")
    variants.extend(f"noise015_{k:02d}" for k in range(len(SEEDS)))
    plan = []
    for name in variants:
        n = 54 if name.startswith("missed") else 55
        src = "base" if name.startswith("Tx") else name
        factor = float(name[2:]) if name.startswith("Tx") else 1.
        plan.append((name, f"data/{src}.bin", n, factor))
    return raw, noisy, temps, plan


def write_binary(name, x):
    if x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError(f"invalid coordinates for {name}")
    path = DATA / f"{name}.bin"
    np.ascontiguousarray(x, dtype="<f8").tofile(path)


def prepare(noisy, temps, plan):
    DATA.mkdir(parents=True, exist_ok=True)
    runs = []
    for label in "ABC":
        src = SHORT / f"robust_{label}.npz"
        if hashlib.sha256(src.read_bytes()).hexdigest() != noisy["sha256"][src.name]:
            raise ValueError(f"input hash mismatch for {src}")
        with np.load(src, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["temps"], temps)
            x = f["pos"]
            if bool(f["partial"]) or x.shape != (25, 600, 55, 2):
                raise ValueError(f"unexpected shape or incomplete file {src}")
            runs.append(x)
    base = np.stack(runs, axis=1)
    write_binary("base", base)
    (DATA / "temps.txt").write_text("".join(f"{t:g}\n" for t in temps),
                                    encoding="ascii", newline="\n")
    np.testing.assert_array_equal(np.loadtxt(DATA / "temps.txt"), temps)

    # Follow robustness_analyze.py.  The drop draw is shared by the last
    # two conditions, and occurs *after* the four position-noise draws.
    rng = np.random.Generator(np.random.PCG64(7))
    perturbed = {f"noise{s:g}": np.empty_like(base) for s in SIGMA}
    for key in ("missed1", "missed1_noise0.03"):
        perturbed[key] = np.empty((25, 3, 600, 54, 2), dtype=np.float64)
    for t, runs_at_t in enumerate(base):
        for r, shots in enumerate(runs_at_t):
            for s in SIGMA:
                dest = perturbed[f"noise{s:g}"][t, r]
                for i, p in enumerate(shots):
                    dest[i] = p + rng.normal(scale=s, size=p.shape)
            drop = rng.integers(55, size=len(shots))
            for i, (p, k) in enumerate(zip(shots, drop)):
                reduced = np.delete(p, k, axis=0)
                perturbed["missed1"][t, r, i] = reduced
                perturbed["missed1_noise0.03"][t, r, i] = (
                    reduced + rng.normal(scale=.03, size=reduced.shape))
    for name, x in perturbed.items():
        write_binary(name, x)
    del perturbed

    # The 16 trials in imaging_noise.py each start their own PCG64 stream.
    draw = np.empty_like(base)
    for k, seed in enumerate(SEEDS):
        rng = np.random.Generator(np.random.PCG64(seed))
        for t, runs_at_t in enumerate(base):
            for r, shots in enumerate(runs_at_t):
                draw[t, r] = shots + rng.normal(scale=.15, size=shots.shape)
        write_binary(f"noise015_{k:02d}", draw)
    for name, src, n, factor in plan:
        if (HERE / src).stat().st_size != 25 * 1800 * n * 2 * 8:
            raise ValueError(f"wrong file size for {name}")
    (DATA / "plan.tsv").write_text(
        "".join(f"{v}\t{src}\t{n}\t{factor:g}\n" for v, src, n, factor in plan),
        encoding="ascii", newline="\n")
    print(f"Wrote {len(plan)} variants, {len(set(x[1] for x in plan))} position files", flush=True)


def classify(row, temps):
    name, src, n, factor = row
    x = np.fromfile(HERE / src, dtype="<f8").reshape(25, 1800, n, 2)
    attractive = np.empty((25, 1800), dtype=np.bool_)
    pairs = np.empty_like(attractive, dtype=np.uint16)
    i, j = np.triu_indices(n, k=1)
    codes = np.asarray(i * 55 + j, dtype=np.uint16)
    for t, tau in enumerate(temps):
        scale = 2 * np.sinh(1.0 / (tau * factor))
        for start in range(0, 1800, 60):
            block = slice(start, start + 60)
            shots = x[t, block]
            dx = shots[:, :, None, 0] - shots[:, None, :, 0]
            dy = shots[:, :, None, 1] - shots[:, None, :, 1]
            d2 = dx * dx + dy * dy
            kernel = np.exp(-d2 / scale)
            # Keep the upper triangle of the raw inverse (no symmetrization).
            c = (np.linalg.inv(kernel) * kernel)[:, i, j]
            magnitude = np.abs(c) * np.sqrt(d2[:, i, j])
            if not np.isfinite(magnitude).all():
                raise FloatingPointError(f"nonfinite pair in {name}, tau={tau}, block={start}")
            winner = np.argmax(magnitude, axis=1)
            attractive[t, block] = c[np.arange(len(shots)), winner] > 0
            pairs[t, block] = codes[winner]
    print(name, "attractive", int(attractive.sum()), flush=True)
    return attractive, pairs


def reference(plan, temps, workers):
    names = np.array([row[0] for row in plan])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(classify, plan, [temps] * len(plan)))
    attractive, pairs = (np.stack(arrays) for arrays in zip(*results))
    np.savez_compressed(HERE / "reference.npz", names=names, attractive=attractive, pair=pairs)


def archive_data(raw, noisy, temps):
    """Collect the strongest-bond counts and every available short-run flag."""
    pooled = {}
    by_run = {}
    flags = {}
    for key, row in raw["variants"].items():
        c = np.asarray(row["P_att"]) * 1800
        np.testing.assert_allclose(c, np.rint(c), rtol=0, atol=1e-9)
        pooled[key] = np.rint(c).astype(int)
    with np.load(IMAGING / "imaging_signs.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["temps"], temps)
        np.testing.assert_array_equal(f["seeds"], list(SEEDS))
        for name, key in [("base", "base"), ("noise0.1", "noise010"), ("noise0.3", "noise030")]:
            by_run[name] = np.asarray(noisy["replay"][name]["counts"])
            flags[name] = f[key]
        for k, (trial, sign) in enumerate(zip(noisy["trials"], f["noise015"], strict=True)):
            name = f"noise015_{k:02d}"
            by_run[name] = np.asarray(trial["counts"])
            flags[name] = sign
            pooled[name] = by_run[name].sum(axis=-1)
    with np.load(IMAGING / "s3_f11_signs.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["temps"], temps)
        flags["Tx1.1"] = f["f11"]
        by_run["Tx1.1"] = np.asarray(json.loads((IMAGING / "s3_crossings.json").read_text(
            encoding="utf-8"))["f11_counts_per_run"]).T
        for name, key in [("Tx0.8", "f08"), ("Tx0.9", "f09"), ("Tx1.2", "f12")]:
            np.testing.assert_array_equal(pooled[name], f["counts_" + key])
    for name, sign in flags.items():
        if sign.dtype != np.bool_ or sign.shape != (25, 3, 600):
            raise ValueError(f"unexpected archived flags for {name}")
        np.testing.assert_array_equal(sign.sum(axis=-1), by_run[name])
        np.testing.assert_array_equal(by_run[name].sum(axis=-1), pooled[name])
    return pooled, by_run, flags


def validate(raw, noisy, temps, plan):
    names = [row[0] for row in plan]
    np.testing.assert_array_equal(np.loadtxt(DATA / "temps.txt"), temps)
    rows = (DATA / "plan.tsv").read_text(encoding="ascii").splitlines()
    if rows != [f"{v}\t{src}\t{n}\t{factor:g}" for v, src, n, factor in plan]:
        raise ValueError("unexpected data/plan.tsv")
    with np.load(HERE / "reference.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["names"], names)
        signs, pairs = f["attractive"], f["pair"]
    if (signs.shape != (len(plan), 25, 1800) or pairs.shape != signs.shape
            or signs.dtype != np.bool_ or pairs.dtype != np.uint16):
        raise ValueError("invalid binary64 arrays")
    pooled, by_run, flags = archive_data(raw, noisy, temps)
    fingerprints = {}
    for filename in sorted({row[1] for row in plan}):
        with (HERE / filename).open("rb") as f:
            fingerprints[filename] = hashlib.file_digest(f, "sha256").hexdigest()
    summary = dict(
        numpy=np.__version__, input_sha256=noisy["sha256"], rng="PCG64", legacy_seed=7,
        coordinates_sha256=fingerprints,
        noise015_seeds=list(SEEDS), temperatures=temps.tolist(), run_order="ABC", shots_per_run=600,
        shape=list(signs.shape), total=signs.size,
        classifier="Binary64 np.linalg.inv(K) * K, strict upper triangle, max abs(c) times distance",
        pair_code="i*55+j, 0 <= i < j, after deletion for both 54-particle variants",
        index_convention="zero-based shot within each run",
        pooled_cells=len(pooled)*len(temps), per_run_cells=len(by_run)*len(temps)*3,
        archived_flags=sum(s.size for s in flags.values()),
        variants_with_flags=list(flags), pooled_differences=[], per_run_differences=[],
        flag_differences=[], identity_retention_differences=[], run_spread_differences=[],
        variants={})
    for q, (name, src, n, factor) in enumerate(plan):
        codes = pairs[q]
        if not np.all((codes // 55 < codes % 55) & (codes % 55 < n)):
            raise ValueError(f"invalid pair codes for {name}")
        obs = signs[q].reshape(25, 3, 600)
        counts = obs.sum(axis=-1)
        total = counts.sum(axis=-1)
        detail = dict(N=n, factor=factor, counts_by_run=counts.tolist(),
                      pooled_counts=total.tolist(), archived_counts=pooled[name].tolist())
        summary["variants"][name] = detail
        for t in np.flatnonzero(total != pooled[name]):
            summary["pooled_differences"].append(dict(
                name=name, tau=float(temps[t]), archived=int(pooled[name][t]), binary64=int(total[t])))
        if name in by_run:
            for t, r in np.argwhere(counts != by_run[name]):
                summary["per_run_differences"].append(dict(
                    name=name, tau=float(temps[t]), run="ABC"[r], archived=int(by_run[name][t, r]),
                    binary64=int(counts[t, r])))
            for t, r, i in np.argwhere(obs != flags[name]):
                summary["flag_differences"].append(dict(
                    name=name, tau=float(temps[t]), run="ABC"[r], shot=int(i),
                    archived=bool(flags[name][t, r, i]), binary64=bool(obs[t, r, i])))
        if name in raw["variants"]:
            row = raw["variants"][name]
            spread = (counts / 600).std(axis=1, ddof=1)
            for t in np.flatnonzero(abs(spread - row["run_spread"]) > 1.e-14):
                summary["run_spread_differences"].append(dict(
                    name=name, tau=float(temps[t]), archived=row["run_spread"][t],
                    binary64=float(spread[t])))
            if "identity_retained" in row:
                retained = np.sum(codes == pairs[0], axis=1)
                expected = np.rint(np.asarray(row["identity_retained"]) * 1800).astype(int)
                np.testing.assert_allclose(expected/1800, row["identity_retained"], rtol=0, atol=1e-14)
                detail["pair_retained_counts"] = retained.tolist()
                for t in np.flatnonzero(retained != expected):
                    summary["identity_retention_differences"].append(dict(
                        name=name, tau=float(temps[t]), archived=int(expected[t]),
                        binary64=int(retained[t])))
    # The public archive also gives 12 individual cold reference pairs.
    cold = SHORT / "shot_precision_check.json"
    if cold.exists():
        cases = json.loads(cold.read_text(encoding="utf-8"))["cases"]
        summary["archived_cold_cases"] = len(cases)
        summary["cold_case_differences"] = []
        for case in cases:
            key = {.4: "base", .32: "Tx0.8"}[case["T_assigned"]]
            q, t = names.index(key), list(temps).index(case["T_true"])
            si = "ABC".index(case["run"]) * 600 + case["sample_index"]
            pair = list(divmod(int(pairs[q, t, si]), 55))
            sign = bool(signs[q, t, si])
            if (pair != case["strongest64"] or sign != case["attractive64"]
                    or pair != case["strongest_high"] or sign != case["attractive_high"]):
                summary["cold_case_differences"].append(dict(
                    name=key, archived=case, pair=pair, attractive=sign))
    # Archives store only pooled counts for the disputed cold condition.
    # This individual result is a property of this replay.
    q, t, pos = names.index("Tx0.8"), list(temps).index(.44), 1200 + 52
    summary["cold_shot_replay"] = dict(
        name="Tx0.8", tau=.44, run="C", shot=52, attractive=bool(signs[q, t, pos]),
        pair=list(divmod(int(pairs[q, t, pos]), 55)))
    (HERE / "reference.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    for key in summary:
        if key.endswith("_differences"):
            print(key, len(summary[key]), summary[key][:5])
    print("cold_shot_replay", summary["cold_shot_replay"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true", help="generate data/ only")
    mode.add_argument("--reference-only", action="store_true", help="use existing data/")
    mode.add_argument("--validate-only", action="store_true", help="check existing reference.npz")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    raw, noisy, temps, plan = metadata()
    if not args.reference_only and not args.validate_only:
        prepare(noisy, temps, plan)
    if not args.inputs_only:
        if not args.validate_only:
            reference(plan, temps, args.workers)
        validate(raw, noisy, temps, plan)
