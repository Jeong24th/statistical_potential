"""Check the saved results of Supplementary Notes 3, 8 and 10 without changing files."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check_plot_sources():
    manifest = load("../verification/low_temperature/data/manifest.json")
    for name, expected in manifest["updated_source_lf_sha256"].items():
        source = (ROOT.parent / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(source).hexdigest() == expected, name
    print("Note 9: current plotting sources match the low-temperature audit manifest.")


def check_shells():
    for path in ("shells/shell_minima.json", "shells/pair_minima.json"):
        for case in load(path)["cases"]:
            for key in ("lowest", "lowest_1_5_9", "lowest_3_7_11"):
                if key in case:
                    point = case[key]
                    assert point["min_projected_eigenvalue"] > 0
                    assert point["max_abs_gradient"] < 1e-12
    searches = load("ref26_audit/analysis/search.json")["cases"]
    shapes = load("ref26_audit/analysis/shape_test.json")
    for case in load("shells/pair_minima.json")["cases"]:
        if case["model"] != "Eq8":
            continue
        t = {"2/3": 1.5, "1/2": 2.0}[case["phi"]]
        repeat = next(r for r in searches if r["t"] == t)
        assert case["starts"] == 1200 and repeat["starts"] == 480
        assert case["lowest"]["occupation"] == "5+10"
        for pattern, key in [("5+10", "lowest"), ("1+5+9", "lowest_1_5_9")]:
            energy = repeat["groups"][pattern]["minimum"]["E"]
            assert abs(energy - float(case[key]["V_total"])) < 1e-10
        for source in ("arxiv", "nsf"):
            row = next(r for r in shapes[source] if r["t"] == t and r["N"] == 15)
            assert abs(row["energy"] - row["gap_to_best"] - repeat["lowest"]) < 1e-10
            assert row["lower_010"] > float(repeat["explicit_energy"])
    extra = load("ref26_audit/analysis/additional_temperatures.json")
    half = extra["eq8_search"]
    assert half["t"] == 0.5 and half["starts"] == sum(g["count"] for g in half["groups"].values()) == 480
    lo, hi = [half["groups"][k]["minimum"] for k in ("5+10", "1+5+9")]
    assert lo["E"] == half["lowest"] and round(lo["E"], 6) == 33.304209
    assert min(lo["lam_min"], hi["lam_min"]) > 0 and max(lo["gradient_inf"], hi["gradient_inf"]) < 1e-10
    gap = hi["E"] - lo["E"]
    assert abs(gap - half["gap_1_5_9_minus_5_10"]) < 1e-10 and round(gap, 6) == 0.060806
    rows = extra["figure4"]
    assert [x["t"] for x in rows] == [1.5, 2.0, 3.0]
    assert [round(x["eq8_mean_r2"], 3) for x in rows] == [2.360, 2.228, 1.973]
    for row in rows:
        result = next(item for item in searches if item["t"] == row["t"])
        assert result["starts"] == 480 and abs(result["lowest"] - row["eq8_energy"]) < 1e-10
        xy = np.array(result["groups"]["5+10"]["minimum"]["xy"])
        assert abs(np.mean(np.sum((xy-xy.mean(axis=0))**2, axis=1)) - row["eq8_mean_r2"]) < 1e-10
    for source in ("nsf", "arxiv"):
        for row in rows:
            data = row[source]
            ratio = data["mean_r2"] / rows[0][source]["mean_r2"]
            assert abs(ratio - data["ratio_to_t1_5"]) < 1e-10
            assert round(ratio, 4) == round(row["t"]/1.5, 4)
            assert data["relative_log"] < 3e-4
            shape = next(x for x in shapes[source] if x["N"] == 15 and x["t"] == row["t"])
            for key in ("relative_force", "relative_log", "energy"):
                assert abs(data[key] - shape[key]) < 1e-10
        assert round(rows[-1]["eq8_energy"], 6) == 19.783301
        assert round(rows[-1][source]["energy"], 6) == 19.934631
        assert round(rows[-1][source]["relative_log"], 6) == 0.000046
    print("Note 3: projected stability, independent shell searches, additional temperatures, radii and shape bounds agree.")


def check_shots():
    for name, digest in load("comparison/long_run_inputs.json").items():
        raw = ROOT.parent / "mc_ensemble" / "out" / name
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == digest, name
    stats = load("comparison/statistics.json")
    for suffix, label, source, key in (
        ("", "ideal", "comparison/fermi_signs.npz", "signs"),
        ("_noise", "noise", "imaging/imaging_signs.npz", "noise015"),
    ):
        with np.load(ROOT / source) as data:
            t = data["temps"]
            signs = data[key]
        if suffix:
            assert signs.shape == (16, 25, 3, 600)
            signs = signs.mean(axis=0)
        else:
            assert signs.shape == (25, 3, 3000)
        gas = signs.mean(axis=(1, 2))
        with (ROOT / f"control/control{suffix}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        control = np.array([int(r["attractive"]) / int(r["shots"]) for r in rows])
        np.testing.assert_allclose([float(r["T"]) for r in rows], t, rtol=0, atol=1e-12)
        actual = np.loadtxt(ROOT / f"comparison/difference{suffix}.csv", delimiter=",", skiprows=1)
        band = stats[label][str(stats["primary_block"])]
        width = band["halfwidth"]
        delta = gas - control
        assert np.count_nonzero(abs(delta) > width) == band["excludes_zero"]
        expected = np.column_stack([t, gas, control, delta, delta-width, delta+width])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    print("Note 8: input hashes, probabilities and band endpoints agree at all 25 temperatures.")


def check_paired():
    from comparison import paired

    with np.load(ROOT/"imaging/imaging_signs.npz") as data:
        t = data["temps"]
        gas = np.stack([data["base"], data["noise015"].mean(axis=0)], axis=-1)
    raw = np.genfromtxt(ROOT/"comparison/control_pairs.csv", delimiter=",", names=True,
                        dtype=None, encoding="utf8")
    np.testing.assert_array_equal(t, raw["T"])
    pairs = np.column_stack([raw[key] for key in ("n00", "n01", "n10", "n11")])
    paired.validate_pairs(t, pairs)
    # Marginal counts alone do not determine the paired variance.
    assert hashlib.sha256(pairs.astype("<i8").tobytes()).hexdigest() == (
        "4ef09cb7f925fc57330d472e9530e52b53d60bbe58fd4c908b9bbdd99c82359d")
    table = np.genfromtxt(ROOT/"comparison/paired.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(t, table["T"])
    ctrl = np.column_stack([pairs[:, 2]+pairs[:, 3], pairs[:, 1]+pairs[:, 3]]) / 20000
    diff = gas.mean(axis=(1, 2))-ctrl
    change = (gas[:, :, :, 1]-gas[:, :, :, 0]).mean(axis=(1, 2))-(pairs[:, 1]-pairs[:, 2])/20000
    estimates = np.column_stack([diff, change])
    for k, name in enumerate(("F0","F015","ind0","ind015")):
        source = gas.mean(axis=(1, 2)) if k < 2 else ctrl
        np.testing.assert_allclose(table[name], source[:, k % 2], rtol=0, atol=1e-12)
    stats = load("comparison/paired_statistics.json")
    assert (stats["seed"],stats["stream"],stats["replicates"],stats["primary_block"]) == (8716001,2,10000,20)
    for block in (20,10,50):
        widths = paired.bootstrap(gas, pairs, estimates, block)
        for i, key in enumerate(("D0","D015","change")):
            y = estimates[:, i]
            saved = stats["blocks"][str(block)][key]
            assert abs(saved["halfwidth"]-widths[i]) < 1e-12
            outside = t[np.abs(y)>widths[i]].tolist()
            assert saved["temperatures_excluding_zero"] == outside and saved["excludes_zero"] == len(outside)
            if key == "change":
                assert outside == [0.44,0.52,0.55,0.62,0.9,1.0,1.15]
            if block == 20:
                for suffix, factor in (("",0),("_lo",-1),("_hi",1)):
                    np.testing.assert_allclose(table[key+suffix], y+factor*widths[i], rtol=0, atol=1e-12)
    print("Note 8: all paired control cells, gas changes and simultaneous bands agree.")


def check_triangles():
    with (ROOT / "triangle/exact.csv").open(newline="") as stream:
        values = {float(r["t"]): float(r["P_obtuse"]) for r in csv.DictReader(stream)}
    assert values[0] == 15/32 and values[np.inf] == 3/4
    assert np.all(np.diff([values[t] for t in sorted(values)]) > 0)
    points = load("triangle/quadrature.json")["results"]
    assert len(points) == 10
    for point in points:
        exact = values[float(point["t"])]
        assert abs(exact - float(point["probability_tanh_sinh"])) < 1e-12
    print("Note 10: the limits, monotonicity on the saved grid and quadrature agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to run the checks.")
    check_shells()
    check_shots()
    check_paired()
    check_plot_sources()
    check_triangles()
    subprocess.run([sys.executable, "-B", str(ROOT / "s3_precision/check_results.py")], check=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "s21_precision/check_results.py")], check=True)
