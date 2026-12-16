"""N = 15 checks for Eq. (8) and Fig. 4 of Ref. [26].

The code uses t for τ = k_B T / (ℏω), called α in Ref. [26]. Energies are
in ℏω and lengths in oscillator units, except for the arbitrary plot units.
Run python -B additional_temperatures.py with the inputs from search.py
and shape_test.py in this directory. The searches test local stability only.
"""
import json
from pathlib import Path

import search
import numpy as np
from scipy.optimize import brentq, minimize

HERE = Path(__file__).resolve().parent


def search_at_t_half():
    """Repeat the six start families of search.py with all 30 coordinates free."""
    t = 0.5
    rng = np.random.default_rng([74737291, int(10*t)])
    groups = {}
    for family in range(6):
        for _ in range(80):
            fit = minimize(search.fn, search.start(rng, family), args=(t,),
                           method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 700})
            assert np.max(np.abs(fit.jac)) < 1e-5
            # Newton refinement and Hessian projection perpendicular to rotation.
            m = search.polish(fit.x, t)
            assert m["gradient_inf"] < 1e-10 and m["lam_min"] > 1e-9
            shell = search.shape(np.asarray(m["xy"]))
            group = groups.setdefault(shell, {"count": 0, "minimum": m})
            group["count"] += 1
            if m["E"] < group["minimum"]["E"]:
                group["minimum"] = m
    for group in groups.values():
        m = group["minimum"]
        m["energy80"] = search.energy80(m["xy"], t)
        assert abs(float(m["energy80"]) - m["E"]) < 1e-11
    best = groups["5+10"]["minimum"]["E"]
    gap = groups["1+5+9"]["minimum"]["E"] - best
    assert best == min(g["minimum"]["E"] for g in groups.values()) and gap > 0
    return dict(t=t, starts=480, groups=groups, lowest=best, gap_1_5_9_minus_5_10=gap)


def mean_r2(x):
    return float(np.mean(np.sum((x - x.mean(axis=0))**2, axis=1)))


def plotted_shape(x, t):
    """Evaluate both relative gradient norms at their own optimal scales."""
    assert x.shape == (search.N, 2)
    r2 = mean_r2(x)
    q = ((x - x.mean(axis=0)) / np.sqrt(r2)).ravel()
    s = brentq(lambda a: q @ search.fn(a*q, t)[1], 0.01, 3.0, xtol=1e-14)
    energy, gradient = search.fn(s*q, t)
    eta = np.linalg.norm(gradient) / np.linalg.norm(s*q)
    # W(y) = |y|²/2 - sum_{i<j} log |y_i - y_j|² has optimal RMS radius sqrt(N-1).
    y = np.sqrt(search.N - 1) * q.reshape(-1, 2)
    d = search.D @ y
    grad = y - 2 * search.D.T @ (d / np.sum(d*d, axis=1, keepdims=True))
    eta_log = np.linalg.norm(grad) / np.linalg.norm(y)
    return dict(mean_r2=r2, mean_r2_over_t=r2/t, best_rms=s, energy=float(energy),
                relative_force=float(eta), relative_log=float(eta_log))


def figure4():
    cases = json.loads((HERE / "search.json").read_text())["cases"]
    reference = json.loads((HERE / "shape_test.json").read_text())
    plots = {key: np.loadtxt(HERE / name, delimiter=",", skiprows=1)
             for key, name in [("nsf", "fig4.csv"), ("arxiv", "fig4_arxiv.csv")]}
    rows = []
    for t in (1.5, 2.0, 3.0):
        case = next(c for c in cases if c["t"] == t)
        # Use the unconstrained minimum, including the distorted 5+10 at t = 3.
        m = case["groups"]["5+10"]["minimum"]
        assert m["E"] == case["lowest"] and m["lam_min"] > 0
        r2 = mean_r2(np.asarray(m["xy"]))
        # For the logarithmic comparison x = sqrt(t) y, so mean r² scales as t.
        row = dict(t=t, eq8_energy=m["E"], eq8_mean_r2=r2,
                   eq8_ratio_to_t1_5=r2 / rows[0]["eq8_mean_r2"] if rows else 1.0,
                   log_ratio_to_t1_5=t/1.5)
        for key, data in plots.items():
            p = plotted_shape(data[data[:, 0] == t, 2:], t)
            ref = next(a for a in reference[key] if a["N"] == search.N and a["t"] == t)
            for field in ("best_rms", "energy", "relative_force", "relative_log"):
                assert abs(p[field] - ref[field]) < 1e-10
            p["ratio_to_t1_5"] = p["mean_r2"] / rows[0][key]["mean_r2"] if rows else 1.0
            row[key] = p
        rows.append(row)
    return rows


if __name__ == "__main__":
    results = dict(eq8_search=search_at_t_half(), figure4=figure4())
    path = HERE / "additional_temperatures.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", path.name)
