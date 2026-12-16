"""Check the saved results of Supplementary Notes 3, 8 and 10 without changing files."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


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
    print("Note 3: projected stability, independent shell searches and shape bounds agree.")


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
    check_triangles()
