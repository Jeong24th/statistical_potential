"""Reproduce the finite-temperature comparisons in Supplementary Note 3.

Use Python with NumPy, SciPy and mpmath. The search is unconstrained in 2N
Cartesian coordinates. Units are a_0 and hbar*omega throughout. Run
    python shell_minima.py
to write shell_minima.json and pair_minima.json alongside this script.

The pair controls use Eq. (8) of Ciftja & Batle, Ann. Phys. (Berlin)
531, 1900075 (2019), https://arxiv.org/pdf/2109.03968#page=3, or the
sum of exact trapped two-particle statistical potentials at fixed K.
"""

import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import mpmath as mp
import numpy as np
from scipy.optimize import minimize


SEED = 20261216
PER_FAMILY = 300
GAP = 0.25
RINGS = {
    15: {(1, 5, 9): (0, 0.96, 1.86), (1, 4, 10): (0, 0.9, 1.85),
         (5, 10): (0.78, 1.82)},
    21: {(3, 9, 9): (0.54, 1.45, 2.36), (3, 7, 11): (0.51, 1.32, 2.28),
         (3, 8, 10): (0.52, 1.38, 2.32)},
}


def starts(n, rng):
    """Three families of perturbed rings and one uniform disk ensemble."""
    for counts, radii in RINGS[n].items():
        for _ in range(PER_FAMILY):
            rings = []
            for m, r in zip(counts, radii):
                theta = np.arange(m) * (2*np.pi/m) + rng.uniform(0, 2*np.pi)
                rings.append(r*rng.uniform(0.9, 1.1)*np.c_[np.cos(theta), np.sin(theta)])
            xy = np.vstack(rings) + rng.normal(0, rng.uniform(0.03, 0.30), (n, 2))
            yield "+".join(map(str, counts)), xy.ravel()
    for _ in range(PER_FAMILY):
        theta = rng.uniform(0, 2*np.pi, n)
        r = np.sqrt(rng.random(n)) * np.sqrt(n/3)
        yield "disk", np.c_[r*np.cos(theta), r*np.sin(theta)].ravel()


def objective(x, b, w2, hessian=False):
    """V_total and Cartesian gradient, optionally with the analytic Hessian."""
    X = x.reshape(-1, 2)
    d = X[:, None] - X
    K = np.exp(-np.einsum("abi,abi->ab", d, d)/(2*b))
    sign, ld = np.linalg.slogdet(K)
    if sign <= 0:
        return np.inf, np.zeros_like(x)
    v = (w2/2)*(x@x) - ld/b
    A = np.linalg.inv(K)
    C = A*K
    g = w2*x + 2/b**2*np.einsum("ab,abi->ai", C, d).ravel()
    if not hessian:
        return v, g
    # Differentiate g in the 2N Cartesian basis directions using dA=-A dK A.
    I = np.eye(x.size)
    U = I.reshape(x.size, -1, 2)
    dd = U[:, :, None, :] - U[:, None, :, :]
    dK = -K*np.einsum("abi,kabi->kab", d, dd)/b
    dC = A*dK - K*(A @ dK @ A)
    H = w2*I + 2/b**2*(np.einsum("kab,abi->kai", dC, d)
                       + np.einsum("ab,kabi->kai", C, dd)).reshape(I.shape)
    return v, g, (H+H.T)/2


def pair(x, b, w2, hessian=False):
    """Trapped particles with a pair-additive statistical potential."""
    X = x.reshape(-1, 2)
    d = X[:, None] - X
    minus_r2_over_b = -np.einsum("abi,abi->ab", d, d)/b
    np.fill_diagonal(minus_r2_over_b, -np.inf)
    P = -np.expm1(minus_r2_over_b)
    if (P == 0).any():
        return np.inf, np.zeros_like(x)
    v = (w2/2)*(x@x) - np.log(P).sum()/(2*b)
    L = np.exp(minus_r2_over_b)/P
    g = w2*x - 2/b**2*np.einsum("ab,abi->ai", L, d).ravel()
    if not hessian:
        return v, g
    # Add each pair's curvature to both diagonal blocks and subtract it
    # from the two off-diagonal blocks.
    curv = (4/b**3*np.einsum("ab,abi,abj->abij", L/P, d, d)
            - 2/b**2*L[:, :, None, None]*np.eye(2))
    H = -curv
    ii = np.arange(len(X))
    H[ii, ii] = np.sum(curv, axis=1) + w2*np.eye(2)
    return v, g, H.transpose(0, 2, 1, 3).reshape(x.size, x.size)


def refine(x, b, w2, fun):
    """Newton steps excluding the infinitesimal rotation, with stability tests."""
    x = x.copy()
    for _ in range(8):
        _, g, H = fun(x, b, w2, hessian=True)
        rot = (x.reshape(-1, 2)[:, ::-1]*[-1, 1]).ravel()
        Q = np.linalg.qr(rot[:, None], mode="complete")[0][:, 1:]
        Hred = Q.T @ H @ Q
        if np.linalg.norm(g, np.inf) < 1e-11:
            break
        x -= Q @ np.linalg.solve(Hred, Q.T @ g)
    else:
        raise RuntimeError("Newton iteration did not converge")
    lam = np.linalg.eigvalsh(Hred)[0]
    rot_residual = np.linalg.norm(H @ rot)/np.linalg.norm(rot)
    assert lam > 0 and rot_residual < 1e-9
    # Compare to the Hessian obtained by complex-step differentiation of g.
    Htest = np.stack([fun(x+1j*1e-18*u, b, w2)[1].imag/1e-18
                      for u in np.eye(x.size)])
    err = np.max(np.abs(Htest-H))
    assert err < 1e-8
    return x, lam, rot_residual, err


def high_precision(x, numerator, denominator, model):
    """Re-evaluate the potential and gradient at double-precision coordinates."""
    with mp.workdps(60):
        X = mp.matrix(x.reshape(-1, 2).tolist())
        n = X.rows
        phi = mp.mpf(numerator)/denominator
        b, w2 = (phi, 1) if model == "Eq8" else (mp.sinh(phi), mp.sech(phi/2)**2)
        if model != "collective":
            v = w2/2*mp.fsum(z*z for z in X)
            g = w2*X
            for i in range(n):
                for j in range(i):
                    r2 = sum((X[i, k]-X[j, k])**2 for k in range(2))
                    v -= mp.log(1-mp.exp(-r2/b))/b
                    f = 2/b**2/mp.expm1(r2/b)
                    for k in range(2):
                        g[i, k] -= f*(X[i, k]-X[j, k])
                        g[j, k] += f*(X[i, k]-X[j, k])
            return mp.nstr(v, 22), float(max(map(abs, g)))
        K = mp.matrix(n)
        for i in range(n):
            for j in range(n):
                r2 = sum((X[i, k]-X[j, k])**2 for k in range(2))
                K[i, j] = mp.exp(-r2/(2*b))
        v = w2/2*mp.fsum(z*z for z in X)-mp.log(mp.det(K))/b
        A = K**-1
        g = [w2*X[i, k]+2/b**2*mp.fsum(
            K[i, j]*A[i, j]*(X[i, k]-X[j, k]) for j in range(n))
            for i in range(n) for k in range(2)]
        return mp.nstr(v, 22), float(max(map(abs, g)))


def shells(x):
    r = np.sort(np.linalg.norm(x.reshape(-1, 2), axis=1))
    return np.split(r, np.flatnonzero(np.diff(r) > GAP)+1)


def occupation(x):
    return "+".join(str(len(group)) for group in shells(x))


def audit(candidate, trials, b, w2, num, den, model):
    energy, idx, family, x, _ = candidate
    x, lam, rot, herr = refine(x, b, w2, objective if model == "collective" else pair)
    v, gmax = high_precision(x, num, den, model)
    assert abs(float(v)-energy) < 1e-8 and gmax < 1e-9
    groups = shells(x)
    key = occupation(x)
    by_start = {}
    for e, _, label, y, g in trials:
        hit = abs(e-float(v)) < 1e-8 and g < 1e-5 and occupation(y) == key
        by_start[label] = by_start.get(label, 0) + int(hit)
    print(key, v, "hits", by_start, "max|grad|", gmax, "min eig", lam, flush=True)
    return dict(occupation=key, V_total=v, selected_start_index=idx,
                selected_start_family=family, matches_by_family=by_start,
                max_abs_gradient=gmax, min_projected_eigenvalue=lam,
                rotation_residual=rot, max_hessian_check_error=herr,
                mean_radii=[float(r.mean()) for r in groups],
                min_inter_shell_gap=min(s[0]-r[-1] for r, s in zip(groups, groups[1:])),
                max_intra_shell_gap=max(np.diff(r).max() for r in groups if len(r)>1),
                sorted_radii=np.concatenate(groups).tolist(), xy=x.reshape(-1, 2).tolist())


def search(n, num, den, model="collective"):
    assert model in {"collective", "Eq8", "matched_K"}
    fun = objective if model == "collective" else pair
    rng = np.random.default_rng([SEED, n, num, den])
    b, w2 = np.sinh(num/den), np.cosh(num/(2*den))**-2
    if model == "Eq8":
        b, w2 = num/den, 1.0
    trials = []
    print(f"{model} N={n} phi={num}/{den}", flush=True)
    for idx, (label, x) in enumerate(starts(n, rng)):
        fit = minimize(fun, x, args=(b, w2), method="L-BFGS-B", jac=True,
                       options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000, maxls=50))
        trials.append((fit.fun, idx, label, fit.x, np.linalg.norm(fit.jac, np.inf)))
    trials.sort(key=lambda t: t[0])
    out = dict(model=model, N=n, phi=f"{num}/{den}", starts=len(trials),
               final_gradient_below_1e_5=sum(int(t[4]<1e-5) for t in trials))
    best = audit(trials[0], trials, b, w2, num, den, model)
    out["lowest"] = best
    if n == 21:
        other = next(t for t in trials if occupation(t[3]) == "3+7+11")
        second = audit(other, trials, b, w2, num, den, model)
        assert best["occupation"] == "3+9+9" and second["occupation"] == "3+7+11"
        out["lowest_3_7_11"] = second
        with mp.workdps(40):
            dv = mp.mpf(second["V_total"]) - mp.mpf(best["V_total"])
            out["delta_V_total"] = float(dv)
            out["beta_phi_delta_V_total"] = float(mp.sinh(2)*dv)
            out["point_density_ratio"] = float(mp.exp(-mp.sinh(2)*dv))
    if model != "collective":
        other = next(t for t in trials if occupation(t[3]) == "1+5+9")
        second = audit(other, trials, b, w2, num, den, model)
        out["lowest_1_5_9"] = second
        out["delta_1_5_9"] = float(second["V_total"]) - float(best["V_total"])
        out["n_1_4_10"] = sum(occupation(t[3]) == "1+4+10" for t in trials)
    return out


if __name__ == "__main__":
    results = dict(seed=SEED, starts_per_family=PER_FAMILY, gap_threshold=GAP,
                   cases=[search(15, 2, 3), search(15, 1, 2), search(21, 2, 1)])
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    controls = dict(seed=SEED, starts_per_family=PER_FAMILY, gap_threshold=GAP,
                    cases=[search(15, num, den, model)
                           for model in ("Eq8", "matched_K")
                           for num, den in ((2, 3), (1, 2))])
    Path(__file__).with_name("pair_minima.json").write_text(
        json.dumps(controls, indent=2, allow_nan=False)+"\n", encoding="utf-8")
