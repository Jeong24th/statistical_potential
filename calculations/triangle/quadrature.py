"""Deterministic quadrature of the N=3 canonical triangle shape distribution.

Run with Python 3 and mpmath. No input data or sampling routines are used.
Lengths are measured in oscillator units. Let t = k_B T/(hbar omega),
q = exp(-1/t), a = tanh(1/(2t)), and K_ij = exp(-kappa r_ij^2).
Then kappa/a = q/(1-q)^2 = c. The Jacobi vectors are

    u = (x1-x2)/sqrt(2), v = (x1+x2-2x3)/sqrt(6).

After removing the center of mass, let s = a (|u|^2+|v|^2),
x = |u|^2/(|u|^2+|v|^2) and gamma = angle(u,v). Up to a constant
the two-dimensional radial/angle measure including the trap factor is

    s exp(-s) ds dx dgamma/(2 pi).

In units of s/a the squared sides are 2x and
    (3-2x)/2 +/- sqrt(3x(1-x)) cos(gamma).
The angular mean of the determinant at fixed x and s is therefore

    1 - exp(-4cxs) + 2 exp(-3cs)
      - 2 exp(-c(3-2x)s) I_0(2cs sqrt(3x(1-x))).

Perform the s integral with
    integral_0^infinity s exp(-A s) I_0(B s) ds = A/(A^2-B^2)^(3/2).
This leaves a single shape density integrated below. No conditional
probabilities for separate permutations are used. Vertex 3 is obtuse for
x > 3/4. Exchange symmetry and disjointness give the factor three.
"""
import json
from pathlib import Path

import mpmath as mp


TEMPERATURES = ("0.1", "0.15", "0.2", "0.3", "0.5", "0.8", "1", "2", "5", "10")
OUTPUT = Path(__file__).resolve().with_name("quadrature.json")


def shape_density(x, c):
    """Unnormalized radial and angular average of the full determinant."""
    A = 1 + c * (3 - 2*x)
    # Expanded positive expression for A^2 - 12 c^2 x(1-x).
    disc = 1 + 2*c*(3 - 2*x) + (c*(3 - 4*x))**2
    return mp.fsum((1, -(1 + 4*c*x)**-2, 2/(1 + 3*c)**2,
                    -2*A/(disc*mp.sqrt(disc))))


def integrate(temp, precision, method):
    with mp.workdps(precision):
        inv_t = 1 / mp.mpf(temp)
        # Evaluate c from the hyperbolic functions, independently of q.
        c = 1 / (4 * mp.sinh(inv_t/2)**2)
        cut = mp.mpf(3)/4
        def f(x):
            return shape_density(x, c)
        # Break at the vertex threshold, where the averaged integrand can
        # have a narrow feature at high temperature.
        left = mp.quad(f, [0, cut], method=method)
        right = mp.quad(f, [cut, 1], method=method)
        if not (left > 0 and right > 0):
            raise ArithmeticError("Nonpositive integrated shape weight")
        return 3*right/(left+right), right, left+right


def closed_form(temp):
    q = mp.exp(-1 / mp.mpf(temp))
    z = (1-q)/mp.sqrt(1+q+q*q)
    return mp.mpf(3)/4 - 9*z**2/(8*(1+z)**2*(2-z**2))


def main():
    results = []
    with mp.workdps(70):
        max_error = mp.mpf(0)
        max_spread = mp.mpf(0)
        for temp in TEMPERATURES:
            p, vertex, norm = integrate(temp, 60, "tanh-sinh")
            check, _, _ = integrate(temp, 40, "gauss-legendre")
            analytic = closed_form(temp)
            err = abs(p-analytic)
            spread = abs(p-check)
            max_error = max(max_error, err)
            max_spread = max(max_spread, spread)
            if err >= mp.mpf("1e-28") or spread >= mp.mpf("1e-23"):
                raise ArithmeticError(f"Convergence check failed at t={temp}")
            results.append({
                "t": temp,
                "integral_x_0.75_to_1": mp.nstr(vertex, 42),
                "integral_x_0_to_1": mp.nstr(norm, 42),
                "probability_tanh_sinh": mp.nstr(p, 42),
                "probability_gauss_legendre": mp.nstr(check, 30),
                "probability_closed": mp.nstr(analytic, 42),
                "abs_tanh_sinh_minus_closed": mp.nstr(err, 8),
                "abs_tanh_sinh_minus_gauss_legendre": mp.nstr(spread, 8),
            })
            print(temp, mp.nstr(p, 17), mp.nstr(err, 5), mp.nstr(spread, 5),
                  flush=True)
        out = {
            "method": "Full determinant shape density integrated over the Jacobi ratio x",
            "t": "k_B T/(hbar omega)",
            "mpmath": mp.__version__,
            "decimal_working_precision": {
                "tanh_sinh": 60, "gauss_legendre": 40, "closed_form": 70
            },
            "notes": "Differences use unrounded numerical values and are not rigorous error bounds.",
            "max_abs_tanh_sinh_minus_closed": mp.nstr(max_error, 8),
            "max_abs_tanh_sinh_minus_gauss_legendre": mp.nstr(max_spread, 8),
            "results": results,
        }
    OUTPUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
