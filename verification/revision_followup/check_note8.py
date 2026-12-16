"""Verify the crossings of Table S3, the Fig. S20 radii and the N=2 CDF check.

Uses only archived inputs. By default print a summary without writing files.
The optional --output FILE saves individual events, peak tests and CDF diagnostics.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MC = runpy.run_path(str(ROOT / "mc_ensemble/mc_ensemble.py"))
OUT = ROOT / "mc_ensemble/out"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def crossings(t, counts, n, factor=1., reference=None):
    """Use the exact integer excess over half. Deduplicate hits at grid nodes."""
    y = 2 * np.asarray(counts, dtype=np.int64) - n
    assert len(t) == len(y) and np.all(np.diff(t) > 0)
    assert not np.any((y[:-1] == 0) & (y[1:] == 0)), "Plateau at half"
    events = []
    for i, a in enumerate(y):
        if a == 0:
            value, kind = t[i], "exact"
            if 0 < i < len(t)-1 and y[i-1]*y[i+1] > 0:
                kind = "touch"
            indices = [i]
        elif i+1 < len(t) and a*y[i+1] < 0:
            value = t[i] + (t[i+1]-t[i])*a/(a-y[i+1])
            kind, indices = "bracket", [i, i+1]
        else:
            continue
        events.append(dict(tau=value, assigned=factor*value, kind=kind,
                           nodes=t[indices].tolist(), counts=np.asarray(counts)[indices].tolist()))
    if reference is not None:
        assert abs(events[0]["tau"] - reference) < 1e-12
    return dict(denominator=n, events=events)


def half_tests(t, obs):
    data = read("verification/revision_followup/robustness.json")
    np.testing.assert_array_equal(data["temps"], t)
    table = {}
    for key, row in data["variants"].items():
        total = np.array(row["P_att"]) * 1800
        np.testing.assert_allclose(total, total.round(), atol=1e-9, rtol=0)
        factor = float(key[2:]) if key.startswith("Tx") else 1.
        table[key] = crossings(t, total.round(), 1800, factor, row["T_cross"])
    noise = read("calculations/imaging/imaging_noise.json")
    trials = {}
    with np.load(ROOT / "calculations/imaging/imaging_signs.npz") as a:
        np.testing.assert_array_equal(t, a["temps"])
        counts = a["noise015"].sum(axis=-1)
        for row, seed, c in zip(noise["trials"], a["seeds"], counts, strict=True):
            assert seed == row["seed"]
            np.testing.assert_array_equal(c, row["counts"])
            trials[str(seed)] = crossings(t, c.sum(axis=-1), 1800, reference=row["crossing"])
    table["noise0.15_mean"] = crossings(t, counts.sum(axis=(0, 2)), 1800*len(counts),
                                       reference=noise["averaged_curve"]["crossing"])
    other = {"long_pooled": crossings(t, (obs[..., 4] > 0).sum(axis=(0, 2)), 9000)}
    for label, run in zip("ABC", obs):
        other["long_" + label] = crossings(t, (run[..., 4] > 0).sum(axis=1), 3000)
    for name in ("control", "control_noise"):
        rows = np.genfromtxt(ROOT / f"calculations/control/{name}.csv", delimiter=",", names=True,
                             usecols=(0, 1, 2))
        np.testing.assert_array_equal(t, rows["T"])
        assert np.all(rows["shots"] == 20000)
        other[name] = crossings(t, rows["attractive"], 20000)
    return dict(method="Ascending true tau. Each bracket has opposite signs of 2*count - denominator. "
                "Linearly interpolate. Count an exact grid value once. A touch has equal signs on both sides. "
                "Table S3 includes all pooled events. Legacy scalar fields store the first. noise0.15_mean averages 16 draws per "
                "original shot before interpolation. Its denominator counts repeated draws, not independent shots.",
                multiple_table=[k for k,v in table.items() if len(v["events"])>1],
                multiple_noise_seeds=[k for k,v in trials.items() if len(v["events"])>1],
                table_s3=table, noise_realizations=trials, other=other)


def guides():
    cfg = read("verification/low_temperature/data/configurations.json")
    rows = read("verification/revision_followup/mode_vs_phi.json")["rows"]
    result = {}
    for regime, key in zip("PIG", ["phi_2_refined", "phi_1", "phi_0p5"]):
        r = np.sort(np.linalg.norm(np.asarray(cfg[key]["positions"]), axis=1))
        values = [x["r3"] for x in rows if x["regime"] == regime]
        result[regime] = dict(source=key, phi=cfg[key]["beta"], r1=r[0], r3=r[2],
                              r3_scan_range=[min(values), max(values)])
    return result


def peaks(grid, y):
    """Retain raw local maxima above 5% and the exact archived separation test."""
    k = 1 + np.flatnonzero((y[1:-1]>y[:-2]) & (y[1:-1]>=y[2:]) & (y[1:-1]>.05*y.max()))
    drops = [1-y[i:j+1].min()/min(y[i], y[j]) for i, j in zip(k, k[1:])]
    return dict(maxima=grid[k].tolist(), drops=drops, resolved=MC["_sig_modes"](grid, y))


def kde_checks(t, obs):
    summary = read("mc_ensemble/out/N55_summary.json")["per_T"]
    counts, multiple, exceptions, plotted = {}, [], [], []
    for i, tau in enumerate(t):
        for col in (0, 2):
            radius = f"r{col+1}"
            ref = summary[i]["modality_"+radius]
            runs = obs[:, i, :, col]
            for j, x in enumerate([runs.ravel(), *runs]):
                group = ("pooled", "A", "B", "C")[j]
                for b, scale in enumerate((0.8, 1., 1.4)):
                    data = peaks(*MC["_kde"](x, scale))
                    if j == 0 or scale == 1.:
                        saved = ref["modes_by_bw"][b] if j == 0 else ref["modes_per_run"][j-1]
                        np.testing.assert_allclose(data["resolved"], saved, rtol=0, atol=1e-12)
                    record = dict(tau=tau, radius=radius, group=group, scale=scale, **data)
                    key = f"{group}/{radius}/{scale}"
                    counts[key] = counts.get(key, 0) + 1
                    if len(data["maxima"]) > 1:
                        multiple.append(record)
                    if len(data["resolved"]) != 1:
                        exceptions.append(record)
            if tau in (.4, .62, 1., 1.5, 2.):
                # make_si_figs.py uses a different, unpadded 300-node plotting grid.
                x = runs.ravel()
                grid = np.linspace(0., max(1.2, x.max()*1.05), 300)
                h = 1.06 * x.std() * len(x)**(-.2)
                y = np.exp(-.5*((grid[:,None]-x)/h)**2).sum(axis=1)
                plotted.append(dict(tau=tau, radius=radius, **peaks(grid, y)))
    return dict(method="400-node padded grid. Gaussian h = scale * 1.06 * std(ddof=0) * n^(-1/5). "
                "Maxima exceed 5% of global maximum. Drops are fractions below the lower adjacent peak. "
                "The repository resolves peaks if the trough is <=85% of the smaller retained peak. "
                "Archive checks all pooled scales and each run at 1.0. This replay also checks individual "
                "runs at 0.8 and 1.4. The plotted grid is evaluated separately at scale 1.0.",
                checks=sum(counts.values()), counts=counts, exceptions=exceptions,
                raw_multiple_peaks=multiple, plotted_grid=plotted)


def pair_validation(tau):
    # Archived N=2 obs lack separations. Reproduce the auxiliary chain in validate().
    rng = np.random.default_rng(8)
    b, w = MC["params"](tau)
    x = MC["random_seed_cfg"](2, rng)
    old = MC["logweight"](x, b, w)
    samples = []
    for step in range(46000):
        for _ in range(2):
            a = rng.integers(2)
            keep = x[a].copy()
            x[a] += .5*np.sqrt(tau)*rng.normal(size=2)
            new = MC["logweight"](x, b, w)
            if np.log(rng.random()) < new-old:
                old = new
            else:
                x[a] = keep
        if step >= 6000 and step % 4 == 0:
            samples.append(np.linalg.norm(x[0]-x[1])/np.sqrt(2.))
    n = len(samples)
    ess = n / MC["autocorr_time"](samples)
    s = np.sort(samples)
    grid = np.linspace(1e-4, max(6., 1.2*s.max()), 2000)
    emp = np.searchsorted(s, grid) / n
    approx = np.cumsum(MC["exact_pair_pdf"](tau, grid)) * (grid[1]-grid[0])
    approx /= approx[-1]
    A, B = .5*b*w**2, .5*b*w**2 + 2/b
    def cdf(z):
        return 1-(B*np.exp(-A*z*z)-A*np.exp(-B*z*z))/(B-A)
    return dict(tau=tau, n=n, ess=ess, threshold=1.36/np.sqrt(ess),
                archived_grid=max(abs(emp-approx)), analytic_grid=max(abs(emp-cdf(grid))),
                analytic_supremum=max(max(abs(cdf(s)-(np.arange(n)+j)/n)) for j in [0,1]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This check needs Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON report")
    args = parser.parse_args()
    temps = np.array(read("verification/revision_followup/robustness.json")["temps"])
    obs = []
    for run in "ABC":
        with np.load(OUT / f"N55_run{run}.npz") as data:
            np.testing.assert_array_equal(temps, data["temps"])
            obs.append(data["obs"])
    obs = np.stack(obs)
    result = dict(numpy=np.__version__, guides_in_a0=guides(),
                  crossings=half_tests(temps, obs), kde=kde_checks(temps, obs),
                  N2=dict(method="Replay mc_ensemble.validate auxiliary separation chain with seed 8. "
                          "s=|x1-x2|/sqrt(2), b=sinh(1/tau), w=sech(1/(2*tau)), A=b*w^2/2, B=A+2/b. "
                          "CDF(s)=1-[B exp(-A s^2)-A exp(-B s^2)]/(B-A). Grid max uses 2000 nodes. "
                          "Supremum checks both sides of each empirical jump. Threshold 1.36/sqrt(ESS) is heuristic.",
                          results=[pair_validation(t) for t in (.5, 1.)]))
    for row in read("verification/revision_followup/mode_vs_phi.json")["rows"]:
        radii = result["guides_in_a0"][row["regime"]]
        if row["phi"] == radii["phi"]:
            np.testing.assert_allclose([row["r_min"], row["r3"]],
                                       [radii["r1"], radii["r3"]], rtol=0, atol=1e-10)
    events = result["crossings"]["table_s3"]["Tx1.1"]["events"]
    assigned = [round(float(e["assigned"]), 3) for e in events]
    assert assigned == [0.636, 0.648, 0.667]
    s3 = read("calculations/imaging/s3_crossings.json")
    intervals = s3["baseline_bootstrap"]["intervals"]
    for row in read("verification/revision_followup/mc_sampling_diagnostics.json")["block_bootstrap"]:
        both = intervals[str(row["block_length"])]
        np.testing.assert_allclose(both["first"], row["crossing_ci95"], atol=1e-12, rtol=0)
        for endpoint in ("first", "last"):
            lo, hi = both[endpoint]
            assert all(lo <= hit["assigned"] <= hi for hits in s3["calibration"].values() for hit in hits)
    assert result["crossings"]["multiple_table"] == ["Tx1.1"]
    for factor, hits in s3["calibration"].items():
        observed = result["crossings"]["table_s3"][factor]["events"]
        for field in ("tau", "assigned"):
            np.testing.assert_allclose([e[field] for e in observed], [h[field] for h in hits],
                                       atol=1e-12, rtol=0)
    trials = result["crossings"]["noise_realizations"]
    noise = [e["tau"] for row in trials.values() for e in row["events"]]
    assert len(noise) == 22 and (round(min(noise), 3), round(max(noise), 3)) == (.614, .680)
    assert len(result["crossings"]["multiple_noise_seeds"]) == 3
    assert result["kde"]["checks"] == 600 and not result["kde"]["exceptions"]
    print("Table S3, f=1.1, assigned crossings:", assigned)
    print("Fig. S20, third radii at G, I and P minima:",
          [round(float(result["guides_in_a0"][x]["r3"]), 3) for x in "GIP"])
    print("600 density checks, no resolved second peak.")
    for row in result["N2"]["results"]:
        print("N=2, tau={tau}, grid CDF distance {archived_grid:.6f}, "
              "analytic CDF distance on the same grid {analytic_grid:.6f}".format(**row))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                               encoding="utf8")
