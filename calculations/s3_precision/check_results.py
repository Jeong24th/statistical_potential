"""Rebuild Table S3 from the saved decisions and compare the earlier archives.

Run python -B check_results.py here. This check reads no positions and does
not rerun the numerical kernels. All shot indices and pair codes are zero based.
"""
import argparse
import csv
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal, assert_equal

HERE = Path(__file__).resolve().parent
IMAGING = HERE.parent / "imaging"
TRIALS = [f"noise015_{i:02d}" for i in range(16)]
NAMES = ["base", "noise0.01", "noise0.03", "noise0.1", "noise0.3", "Tx0.9",
         "Tx1.1", "Tx0.8", "Tx1.2", "missed1", "missed1_noise0.03"] + TRIALS
SHAPE = (27, 25, 1800)


def read(path):
    return (HERE / path).read_text(encoding="utf-8-sig")


def rows(path, count):
    data = list(csv.DictReader(read(path).splitlines()))
    assert_equal(len(data), count, path)
    return data


def fields(row, **expected):
    for key, value in expected.items():
        assert_equal(row[key], str(value), f"{key} in {row}")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0, equal_nan=False)


def decisions(path, temps):
    with np.load(HERE / path, allow_pickle=False) as f:
        assert_array_equal(f["names"], NAMES)
        flags, pairs = f["attractive"], f["pair"]
        assert_equal((flags.shape, flags.dtype), (SHAPE, np.dtype(bool)))
        if path == "high_precision.npz":
            assert_array_equal(f["temps"], temps)
            second = f["second"]
        else:
            second = None
    limits = np.array([54 if n.startswith("missed") else 55 for n in NAMES])
    for codes in (pairs, second):
        if codes is not None:
            assert_equal((codes.shape, codes.dtype), (SHAPE, np.dtype("uint16")))
            i, j = divmod(codes, 55)
            assert_equal(bool(np.all((i < j) & (j < limits[:, None, None]))), True, path)
    if second is not None:
        assert_equal(bool(np.any(pairs == second)), False, "winner repeated as runner-up")
    return flags, pairs, second


def archives(temps, variants, noise, offsets, high, pair, summary):
    """Only 20 of the 27 variants have earlier shot-level flags."""
    runs = high.reshape(27, 25, 3, 600)
    totals = runs.sum(axis=-1)
    assert_array_equal(temps, noise["temperatures"])
    assert_array_equal(temps, offsets["true_tau"])
    assert_equal(list(variants), NAMES[:11])
    retained = 0
    for k, (name, v) in enumerate(variants.items()):
        close(totals[k].sum(axis=1) / 1800, v["P_att"])
        close((totals[k] / 600).std(axis=1, ddof=1), v["run_spread"])
        if "identity_retained" in v:
            close((pair[k] == pair[0]).mean(axis=1), v["identity_retained"])
            retained += 25
    with np.load(IMAGING / "imaging_signs.npz") as f:
        assert_array_equal(f["temps"], temps)
        assert_array_equal(f["seeds"], np.arange(20261216, 20261232))
        assert_array_equal(f["seeds"], [trial["seed"] for trial in noise["trials"]])
        flags = {"base": f["base"], "noise0.1": f["noise010"], "noise0.3": f["noise030"]}
        by_run = {n: noise["replay"][n]["counts"] for n in flags}
        flags.update(zip(TRIALS, f["noise015"], strict=True))
        by_run.update(zip(TRIALS, (trial["counts"] for trial in noise["trials"]), strict=True))
    with np.load(IMAGING / "s3_f11_signs.npz") as f:
        assert_array_equal(f["temps"], temps)
        flags["Tx1.1"] = f["f11"]
        by_run["Tx1.1"] = np.array(offsets["f11_counts_per_run"]).T
        for name, tag in [("Tx0.8", "f08"), ("Tx0.9", "f09"), ("Tx1.2", "f12")]:
            assert_array_equal(totals[NAMES.index(name)].sum(axis=1), f["counts_" + tag])
    for name, observed in flags.items():
        k = NAMES.index(name)
        assert_array_equal(runs[k], observed, name, strict=True)
        assert_array_equal(totals[k], by_run[name], name)
    assert_equal(sum(a.size for a in flags.values()), 900000)
    assert_equal(retained, 100)
    for key, expected in dict(archived_individual_matches=900000, archived_run_counts=1500,
                              archived_count_matches=675, archive_run_sd_matches=275,
                              archive_retention_matches=100).items():
        assert_equal(summary[key], expected, key)


def crossings(temps, counts, denominator):
    """Interpolate every half-probability crossing, including exact grid hits."""
    z = 2 * counts - denominator
    result = []
    for i, value in enumerate(z):
        if value == 0:
            if i and z[i - 1] == 0:
                raise ValueError("ambiguous interval at half probability")
            result.append(temps[i])
        elif i and z[i - 1] * value < 0:
            weight = z[i - 1] / (z[i - 1] - value)
            result.append(temps[i - 1] + weight * (temps[i] - temps[i - 1]))
    return np.array(result)


def table(temps, variants, noise, offsets, high, old, changes, summary):
    curves = iter(rows("curves.csv", 300))
    order = NAMES[:4] + ["noise0.15"] + NAMES[4:11]
    total = 0
    for name, row, record in zip(order, rows("table_s3.csv", 12), summary["table"], strict=True):
        fields(row, **record)
        # Average 16 noise realizations before interpolation. They share gas images.
        group = list(range(11, 27)) if name == "noise0.15" else [NAMES.index(name)]
        n = 1800 * len(group)
        counts = high[group].sum(axis=(0, 2))
        previous = old[group].sum(axis=(0, 2))
        delta = counts - high[0].sum(axis=1) * len(group)
        peak = abs(delta).max()
        assert_equal(peak, abs(previous - old[0].sum(axis=1) * len(group)).max())
        roots = crossings(temps, counts, n)
        close(roots, crossings(temps, previous, n))
        total += len(roots)
        factor = float(name[2:]) if name.startswith("Tx") else 1
        assigned = factor * roots
        if factor != 1:
            saved = offsets["calibration"][name]
            close(roots, [r["tau"] for r in saved])
            close(assigned, [r["assigned"] for r in saved])
        if name == "noise0.15":
            close(counts / n, noise["averaged_curve"]["p"])
            close(roots[0], noise["averaged_curve"]["crossing"])
        else:
            close(roots[0], variants[name]["T_cross"])
        display = ", ".join(f"{x:.3f} ({factor*x:.3f})" if factor != 1 else f"{x:.3f}" for x in roots)
        fields(row, variant=name, evaluations=n*25, crossings=display, max_abs_change=peak/n,
               max_at_tau=", ".join(map(str, temps[abs(delta) == peak])) if peak else "",
               true_tau=", ".join(f"{x:.10f}" for x in roots),
               assigned_tau=", ".join(f"{x:.10f}" for x in assigned) if factor != 1 else "",
               changed_pair=changes[0][group].sum(), changed_sign=changes[1][group].sum())
        for i, tau in enumerate(temps):
            fields(next(curves), variant=name, tau=tau, denominator=n, count_high=counts[i],
                   P_att_high=counts[i]/n, P_att_binary64=previous[i]/n,
                   delta_P_vs_unperturbed=delta[i]/n)
        print(f"{name:18} {display:45} max |delta P| = {peak/n:.6f}")
    assert_equal((total, summary["total_crossings"]), (14, 14))
    trials = summary["noise015_crossings"]
    assert_equal((len(trials), sum(map(len, trials))), (16, 22))
    for counts, saved in zip(high[11:].sum(axis=2), trials, strict=True):
        close(crossings(temps, counts, 1800), saved)


def deeper(temps, high, pair, second, old, old_pair, changes, summary):
    def check_sample(path, size):
        sample = {}
        for row in rows(path, size):
            key = NAMES.index(row["variant"]), int(row["t_index"]), int(row["shot"])
            if min(key) < 0:
                raise ValueError(key)
            gap = Decimal(row["gap"])
            if not 0 < abs(gap) <= 1:
                raise ValueError(row)
            fields(row, pair=pair[key], attractive=int(high[key]))
            assert_equal(gap > 0, bool(high[key]), str(key))
            sample[key] = gap
        assert_equal(len(sample), size, path)
        assert_equal(summary["checks"][path]["checked"], size)
        return sample

    checked = check_sample("deep.csv", 677)
    checked.update(check_sample("deep_suspects.csv", 3068))
    assert_equal((len(checked), summary["unique_deeper_checks"]), (3742, 3742))
    sample = check_sample("deep_80.csv", 10)
    for key, gap in sample.items():
        if abs(checked[key] - gap) > Decimal("1e-25"):
            raise ValueError(f"210-bit and 256-bit gap mismatch at {key}")
    changed = np.argwhere(changes[0] | changes[1])
    for key, row, record in zip(changed, rows("changes.csv", 2), summary["changes"], strict=True):
        fields(row, **record)
        k, i, j = key
        idx = tuple(key)
        fields(row, variant=NAMES[k], temperature=temps[i], run="ABC"[j//600], shot=j%600,
               pair64=list(divmod(int(old_pair[idx]), 55)), pair_high=list(divmod(int(pair[idx]), 55)),
               runner_up=list(divmod(int(second[idx]), 55)), attractive64=old[idx],
               attractive_high=high[idx], archived_count=high[k, i].sum(),
               high_count=high[k, i].sum(), binary64_count=old[k, i].sum())
        close(float(sample[idx]), float(row["signed_gap"]))

    # Three of the ten shots have 80-digit score comparisons and four-component
    # outputs for both ranks. Reconstruct these scores without binary64 rounding.
    cases = json.loads(read("cases_80.json"))
    limbs = json.loads(read("limb_diagnostic.json"))
    assert_equal((len(cases), len(limbs)), (3, 6))
    with localcontext() as context:
        context.prec = 100
        for q, case in enumerate(cases):
            idx = (NAMES.index(case["variant"]), list(temps).index(case["temperature"]),
                   600 * "ABC".index(case["run"]) + case["shot"])
            close(abs(float(sample[idx])), float(case["relative_sign_margin"]))
            winner = Decimal(case["winner"]["signed_weight"])
            runner_up = Decimal(case["second"]["signed_weight"])
            close(float(1 - abs(runner_up / winner)), float(case["relative_pair_margin"]))
            assert_equal(case["double_first_two"][0]["pair"], list(divmod(int(old_pair[idx]), 55)))
            assert_equal(case["double_first_two"][0]["attractive"], bool(old[idx]))
            for rank, (label, codes) in enumerate([("winner", pair), ("second", second)]):
                score, log = case[label], limbs[2*q + rank]
                assert_equal(score["pair"], list(divmod(int(codes[idx]), 55)))
                assert_equal((log["variant"], log["shot"], log["rank"]),
                             (case["variant"], case["shot"], rank + 1))
                weight = Decimal(score["signed_weight"])
                assert_equal(weight > 0, score["attractive"])
                assert_equal(len(log["limbs"]), 4)
                value = sum(Decimal.from_float(x) for x in log["limbs"])
                error = abs((value - weight) / weight)
                assert_equal(error, Decimal(log["relative_error"]))
                if error >= Decimal("3.97e-52"):
                    raise ValueError(log)
            assert_equal(case["winner"]["attractive"], bool(high[idx]))


def cold_checks(folder, temps, high, pair, old, old_pair):
    source = folder / "shot_precision_check.json"
    if not source.is_file():
        source = HERE.parent / "inputs/short/shot_precision_check.json"
    if not source.is_file():
        source = HERE.parents[1] / "verification/revision_followup/shot_precision_check.json"
    checks = json.loads(source.read_text(encoding="utf-8-sig"))
    assert_equal((checks["dps"], len(checks["cases"])), (50, 12))
    selected = set()
    for case in checks["cases"]:
        assert_equal(case["T_true"], 0.4)
        variant = {0.4: "base", 0.32: "Tx0.8"}[case["T_assigned"]]
        shot = "ABC".index(case["run"]) * 600 + case["sample_index"]
        idx = NAMES.index(variant), list(temps).index(case["T_true"]), shot
        selected.add(idx)
        for key, flags, codes in [("64", old, old_pair), ("_high", high, pair)]:
            assert_equal(list(divmod(int(codes[idx]), 55)), case["strongest" + key])
            assert_equal(bool(flags[idx]), case["attractive" + key])
    assert_equal((len(selected), sum(k == 0 for k, _, _ in selected)), (12, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robustness", type=Path, help="path to the earlier robustness.json")
    path = parser.parse_args().robustness
    if path is None:
        path = HERE.parent / "inputs/short/robustness.json"
        if not path.is_file():
            path = HERE.parents[1] / "verification/revision_followup/robustness.json"
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    temps = np.asarray(raw["temps"])
    noise = json.loads(read(IMAGING / "imaging_noise.json"))
    offsets = json.loads(read(IMAGING / "s3_crossings.json"))
    summary = json.loads(read("summary.json"))
    reference = json.loads(read("reference.json"))
    assert_array_equal(temps, reference["temperatures"])
    old, old_pair, _ = decisions("reference.npz", temps)
    high, pair, second = decisions("high_precision.npz", temps)
    cold_checks(path.parent, temps, high, pair, old, old_pair)
    changes = pair != old_pair, high != old
    assert_equal((high.size, changes[0].sum(), changes[1].sum()), (1215000, 2, 1))
    assert_equal((summary["total"], summary["total_pair_changes"], summary["total_sign_changes"]),
                 (1215000, 2, 1))
    archives(temps, raw["variants"], noise, offsets, high, pair, summary)
    cells = iter(rows("cells.csv", 675))
    for k, name in enumerate(NAMES):
        ref = reference["variants"][name]
        assert_array_equal(old[k].reshape(25, 3, 600).sum(axis=2), ref["counts_by_run"])
        assert_array_equal(high[k].sum(axis=1), ref["archived_counts"])
        for i, tau in enumerate(temps):
            a, b, c = high[k, i].reshape(3, 600).sum(axis=1)
            fields(next(cells), variant=name, temperature=tau, shots=1800, runA=a, runB=b, runC=c,
                   count_high=a+b+c, count_archived=a+b+c, count_binary64=old[k, i].sum(),
                   P_att_high=(a+b+c)/1800, n_pair_changed=changes[0][k, i].sum(),
                   n_sign_changed=changes[1][k, i].sum())
    deeper(temps, high, pair, second, old, old_pair, changes, summary)
    table(temps, raw["variants"], noise, offsets, high, old, changes, summary)
    print("Verified 1,215,000 decisions (2 pair changes, 1 sign change vs binary64),")
    print("675 archived counts, 900,000 array entries, 12 cold checks, 12 curves, 14 crossings,")
    print("3,742 distinct deeper checks including 10 at 256 fractional bits.")


if __name__ == "__main__":
    main()
