"""Read-only verification of Fig. S21 from the released classifications.

Recompute the counts, paired comparisons and bootstrap bands. The trajectory
and arithmetic checks below validate the saved records. Repeating the matrix
inversions and generating the positions are separate replay steps.
"""
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal, assert_equal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPARISON = ROOT / "comparison"
sys.dont_write_bytecode = True
sys.path.insert(0, str(COMPARISON))
import compare
import paired


def load(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def rows(path, count):
    with (HERE / path).open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert_equal(len(records), count, str(path))
    return records


def fields(record, **expected):
    for key, value in expected.items():
        actual = record[key]
        if isinstance(actual, str) and not isinstance(value, str):
            actual = float(actual)
        if actual != value:
            raise ValueError(f"{key} expected {value}, found {actual} in {record}")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0, equal_nan=False)


def digest(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256 digest {value}")


def inputs(temps):
    gas = load("gas_input.json")
    assert_equal(gas["source"], load(COMPARISON / "long_run_inputs.json"))
    digest(gas["combined"])
    columns = ("r1", "r2", "r3", "fatt", "ssign", "fmax", "lw")
    for run, seed, init in [("A", 1001, "mixed"), ("B", 2002, "random"), ("C", 3003, "crystal")]:
        doc = load(f"long_replay/match{run}.json")
        fields(doc, run=run, seed=seed, initialization=init, bit_generator="PCG64",
               burn=5000, sweeps=30000, thin=10, swap_every=2, temperatures=temps.tolist(),
               shape=[25, 3000, 55, 2], archive_sha256=gas["source"][f"N55_run{run}.npz"],
               coordinates_npy_sha256=gas["positions"][run],
               replay_observables_sha256=doc["original_observables_sha256"],
               matched_bitwise_per_column=dict.fromkeys(columns, 75000),
               sigma_match=25, acc_rate_match=25, swap_rate_match=24)
        for key, value in doc.items():
            if key.endswith("_sha256"):
                digest(value)
        fields(gas["runs"][run], exact=[75000]*7, max_abs_diff=[0.0]*7)
    ctrl = load("controls_input.json")
    fields(ctrl, seed=10550023, shots_per_temperature=20000, sigma=0.15)
    for name in ("control", "control_noise"):
        digest(ctrl["sha256"][name])
    for tau, row in zip(temps, ctrl["per_temperature"], strict=True):
        fields(row, tau=tau)
        digest(row["clean"])
        digest(row["noisy"])
    return ctrl["per_temperature"]


def check_controls(name, temps, meta, raw, screen, corrected, cond, gap):
    """Reconstruct the original screen and check the archived index lists."""
    for arr in (cond, gap):
        assert_equal(arr.shape, raw.shape)
        assert_equal(np.isfinite(arr).all(), True)
    assert_array_equal(raw, gap > 0)
    check = (cond > 1e15) | (abs(gap) < 1e-16*cond)
    check[np.arange(25), cond.argmax(axis=1)] = True
    check[np.arange(25), abs(gap).argmin(axis=1)] = True
    assert_array_equal(check, screen)
    refs = rows(ROOT / "control" / f"{name}.csv", 25)
    for t, row in enumerate(refs):
        diff = np.flatnonzero(raw[t] != corrected[t])
        assert_array_equal(diff, list(map(int, row["changed_indices"].split())))
        assert_equal(screen[t, diff].all(), True)
        fields(row, T=temps[t], shots=20000, attractive=corrected[t].sum(),
               P_att=corrected[t].mean(), changed=len(diff), n_check=screen[t].sum(),
               delta=corrected[t].sum()-raw[t].sum(), median_cond1=np.median(cond[t]),
               max_cond1=cond[t].max(), n_15=(cond[t] > 1e15).sum(), n_16=(cond[t] > 1e16).sum())
        for key in ("m2_exact", "m2_sample", "m2_se", "norm_error", "m2_error", "tail_bound"):
            assert_equal(float(row[key]), meta[t][key], key)


def deep_checks(name, records, temps, pair, signs):
    gaps = np.full(signs.shape, np.nan)
    mp = np.zeros_like(signs)
    for row in records:
        if row["group"] != name:
            continue
        t, i = int(row["t_index"]), int(row["shot"])
        if not (0 <= t < 25 and 0 <= i < signs.shape[1] and np.isnan(gaps[t, i])):
            raise ValueError(f"Duplicate or invalid fixed-point index {row}")
        gap = Decimal(row["gap"])
        if not 0 < abs(gap) <= 1 or (gap > 0) != signs[t, i]:
            raise ValueError(f"Inconsistent fixed-point gap {row}")
        fields(row, tau=temps[t], pair=pair[t, i], attractive=int(signs[t, i]))
        gaps[t, i] = float(gap)
        if row["gap_80"]:
            mp[t, i] = True
            if abs(gap - Decimal(row["gap_80"])) >= Decimal("1e-26"):
                raise ValueError(f"80-digit gap discrepancy {row}")
    return gaps, mp


def code(value):
    i, j = divmod(int(value), 55)
    return f"{i}-{j}"


def ensemble(name, temps, raw, old, high, reference, screen, records, changes, deep, summary):
    gas = name == "gas"
    shape = (25, 9000 if gas else 20000)
    pair, second, signs = (high[f"{name}_{key}"] for key in ("pair", "second", "attractive"))
    for arr in (raw, signs, reference, screen):
        assert_equal((arr.shape, arr.dtype), (shape, np.dtype(bool)))
    for arr in (old, pair, second):
        assert_equal((arr.shape, arr.dtype), (shape, np.dtype("<u2")))
        i, j = divmod(arr, 55)
        assert_equal((i < j).all(), True, name)
    assert_equal((pair != second).all(), True, name)
    assert_array_equal(reference, signs, name)
    pd, sd = old != pair, raw != signs
    changed = pd | sd
    gaps, mp = deep_checks(name, deep, temps, pair, signs)
    fixed = np.isfinite(gaps)
    assert_equal((screen & ~fixed).any(), False)
    assert_equal((changed & ~mp).any(), False)
    selected = [r for r in changes if r["ensemble"] == name]
    for (t, i), row in zip(np.argwhere(changed), selected, strict=True):
        fields(row, tau=temps[t], run="", index=i, binary64_pair=code(old[t, i]),
               high_pair=code(pair[t, i]), binary64_attractive=int(raw[t, i]),
               high_attractive=int(signs[t, i]), pair_changed=int(pd[t, i]),
               sign_changed=int(sd[t, i]), inside_old_screen=int(screen[t, i]), mp80=1)
        close(float(row["signed_gap"]), gaps[t, i])
        if not 0 < float(row["pair_margin"]) <= abs(float(row["signed_gap"])):
            raise ValueError(row)

    table = [r for r in records if r["ensemble"] == name]
    margins = np.array([[float(r["min_sign_margin"]), float(r["min_pair_margin"])] for r in table])
    assert_equal(margins.shape, (25, 2))
    assert_equal(((margins[:, 0] >= margins[:, 1]) & (margins[:, 1] > 0)).all(), True)
    # The selection includes the smallest absolute signed gap at every temperature.
    close(margins[:, 0], np.nanmin(abs(gaps), axis=1))
    for t, row in enumerate(table):
        fields(row, tau=temps[t], shots=shape[1], raw_attractive=raw[t].sum(),
               archived_attractive=reference[t].sum(), high_attractive=signs[t].sum(),
               P_att=signs[t].mean(), raw_to_high_delta=signs[t].sum()-raw[t].sum(),
               pair_diff=pd[t].sum(), sign_diff=sd[t].sum(), pair_or_sign_diff=changed[t].sum(),
               vs_reference_sign_diff=0, screen_count="" if gas else screen[t].sum(),
               unscreened_pair_diff="" if gas else (pd[t] & ~screen[t]).sum(),
               unscreened_sign_diff="" if gas else (sd[t] & ~screen[t]).sum(),
               n_fixed210=fixed[t].sum(), n_mp80=mp[t].sum())
    fields(summary, evaluations=signs.size, raw_count=raw.sum(), high_count=signs.sum(),
           pair_changes=pd.sum(), sign_changes=sd.sum(), both=(pd & sd).sum(),
           either=changed.sum(), vs_reference_sign_mismatch=0, fixed210=fixed.sum(), mp80=mp.sum(),
           min_sign_margin=margins[:, 0].min(), min_pair_margin=margins[:, 1].min(),
           largest_raw_net_change=abs(raw.mean(axis=1)-signs.mean(axis=1)).max())
    if not gas:
        fields(summary, old_screen=screen.sum(), unscreened_pair_changes=(pd & ~screen).sum(),
               unscreened_sign_changes=(sd & ~screen).sum())
    for method in ("dd", "chol"):
        report = summary["agreement_with_quad"][method]
        fields(report, first=0, second=0, sign=0)
        if not 0 <= report["gap_max_abs"] < 2e-12:
            raise ValueError(report)
    if not 0 <= summary["max_gap_deviation"] < 2e-12:
        raise ValueError(summary)
    print(f"{name}: {signs.size:,} classifications, {pd.sum()} pair and {sd.sum()} sign changes, "
          f"{fixed.sum():,} fixed-point and {mp.sum()} 80-digit checks")
    return signs


def crossings(temps, p):
    d = p - 0.5
    indices = np.flatnonzero(d[1:]*d[:-1] < 0)
    roots = temps[indices] - np.diff(temps)[indices]*d[indices]/np.diff(d)[indices]
    return np.sort(np.r_[temps[d == 0], roots])


def figure(temps, long, clean, noisy, counts):
    with np.load(ROOT / "s3_precision/high_precision.npz", allow_pickle=False) as short:
        assert_array_equal(short["temps"], temps)
        names = list(short["names"])
        flags = short["attractive"]
        base = flags[names.index("base")].reshape(25, 3, 600)
        trials = flags[[names.index(f"noise015_{i:02d}") for i in range(16)]].reshape(16, 25, 3, 600)
    with np.load(ROOT / "imaging/imaging_signs.npz", allow_pickle=False) as archived:
        assert_array_equal(temps, archived["temps"])
        assert_array_equal(base, archived["base"], strict=True)
        assert_array_equal(trials, archived["noise015"], strict=True)
    gas = np.stack((base, trials.mean(axis=0)), axis=-1)
    p = gas.mean(axis=(1, 2))
    q = np.column_stack((clean.mean(axis=1), noisy.mean(axis=1)))
    d = p - q
    estimates = np.column_stack((d, d[:, 1]-d[:, 0]))
    ctrl = dict(T=temps, attractive=clean.sum(axis=1), shots=np.full(25, 20000), P_att=q[:, 0])
    bands = load("bands.json")
    for key, a in zip(("gas", "control", "noisy"), (long, clean, noisy)):
        close(bands[key + "_crossings"], crossings(temps, a.mean(axis=1)))
    stats = load(COMPARISON / "statistics.json")
    paired_stats = load(COMPARISON / "paired_statistics.json")
    for doc in (bands, stats, paired_stats):
        fields(doc, replicates=10000, primary_block=20)
    fields(stats, seed=compare.SEED)
    fields(paired_stats, seed=paired.SEED, stream=2, sigma_a0=0.15, gas_shots=1800,
           gas_noise_draws=16, control_shots=20000, control_noise_draws=1)
    assert_equal((compare.B, paired.B, paired.PRIMARY, paired.NCTRL), (10000, 10000, 20, 20000))
    assert_equal(set(bands["blocks"]), {"10", "20", "50"})
    for block in (20, 10, 50):
        panel_a, width = compare.differences(long.reshape(25, 3, 3000), ctrl,
                                              block, [compare.SEED, 0, block])
        widths = paired.bootstrap(gas, counts, estimates, block)
        key = str(block)
        curves = np.column_stack((panel_a[:, 3], estimates))
        labels = ("long_D0", "paired_D0", "paired_D015", "change")
        for label, curve, half in zip(labels, curves.T, [width, *widths], strict=True):
            report = bands["blocks"][key][label]
            outside = temps[abs(curve) > half].tolist()
            if label == "long_D0":
                ref = stats["ideal"][key]
            else:
                ref = paired_stats["blocks"][key][label.removeprefix("paired_")]
                fields(ref, temperatures_excluding_zero=outside)
            close([report["halfwidth"], ref["halfwidth"]], [half, half])
            fields(report, tau=outside, excludes_zero=len(outside))
            fields(ref, excludes_zero=len(outside))
        if block == 20:
            bounds = [v for z, w in zip(estimates.T, widths) for v in (z, z-w, z+w)]
            panels_bc = np.column_stack((temps, p, q, *bounds))
            saved = np.loadtxt(HERE / "fig_s21.csv", delimiter=",", skiprows=1)
            close(saved, np.column_stack((panel_a, panels_bc[:, 1:])))
            errors = []
            for table, filename in [(panel_a, "difference.csv"), (panels_bc, "paired.csv")]:
                original = np.loadtxt(COMPARISON / filename, delimiter=",", skiprows=1)
                close(table, original)
                errors.append(abs(original-table).max())
            close(bands["max_absolute_table_difference"], max(errors))


def main():
    with np.load(COMPARISON / "fermi_signs.npz", allow_pickle=False) as ref:
        temps, gas = ref["temps"], ref["signs"]
    assert_equal(temps.shape, (25,))
    assert_equal((np.diff(temps) > 0).all(), True)
    assert_equal(gas.shape, (25, 3, 3000))
    meta = inputs(temps)
    all_rows, summaries, tables = [], [], []
    for group, names, source, nfixed in [("gas", ["gas"], "gas_base.npz", 143),
                                          ("controls", ["control", "control_noise"], "baseline.npz", 4444)]:
        deep = rows(group + "_fixed.csv", nfixed)
        changes = rows("controls_changes.csv", 20) if group == "controls" else []
        records = rows(group + "_temperatures.csv", 25*len(names))
        all_rows.extend(records)
        results = load(group + "_result.json")
        assert_equal(set(results), set(names))
        with np.load(HERE / source, allow_pickle=False) as base, \
             np.load(HERE / (group + "_high.npz"), allow_pickle=False) as high:
            assert_array_equal(temps, high["temps"])
            for idx, name in enumerate(names):
                raw, old = base["attractive"][idx], base["pair"][idx]
                if name == "gas":
                    reference, screen = gas.reshape(25, 9000), np.zeros_like(raw)
                    assert_array_equal(raw, reference)
                else:
                    reference, screen = base["corrected"][idx], base["screen"][idx]
                    check_controls(name, temps, meta, raw, screen, reference,
                                   base["condition"][idx], base["gap"][idx])
                tables.append(ensemble(name, temps, raw, old, high, reference, screen,
                                       records, changes, deep, results[name]))
                summaries.append(results[name])
            if group == "controls":
                joint = high["joint"]
    assert_equal(all_rows, rows("all_temperatures.csv", 75))
    for key, total in dict(evaluations=1225000, pair_changes=18, sign_changes=17, both=15,
                           either=20, fixed210=4587, mp80=28, old_screen=3867).items():
        assert_equal(sum(row.get(key, 0) for row in summaries), total, key)
    long, clean, noisy = tables
    counts = np.stack([np.bincount(z, minlength=4) for z in 2*clean + noisy])
    assert_array_equal(joint, counts)
    for path, col in [("joint.csv", "tau"), (COMPARISON / "control_pairs.csv", "T")]:
        for t, r in enumerate(rows(path, 25)):
            assert_equal(float(r[col]), temps[t])
            assert_array_equal([int(r[k]) for k in ("n00", "n01", "n10", "n11")], counts[t])
    figure(temps, long, clean, noisy, counts)
    print("Verified 1,225,000 classifications, 100 joint cells, 4,587 fixed-point records,")
    print("all Fig. S21 curves and endpoints, and 12 simultaneous bands at blocks 10, 20 and 50.")


if __name__ == "__main__":
    main()
