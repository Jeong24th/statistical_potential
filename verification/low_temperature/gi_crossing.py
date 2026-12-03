"""Locate the G/I energy crossing by relaxing the two archived N=55 branches."""

from audit import load_saved_case, original_functions
import numpy as np
from scipy.optimize import brentq, minimize


functions = original_functions()


def branch_energy(start, phi, expected_central_count):
    bp, wp, sigma2 = functions['get_params'](phi)
    result = minimize(functions['V_total_func'], start.ravel(),
                      args=(wp, sigma2, bp), jac=functions['grad_func'],
                      method='L-BFGS-B', options={'ftol': 1e-15, 'gtol': 1e-8, 'maxiter': 3000})
    if not result.success:
        raise RuntimeError(result.message)
    radii = np.linalg.norm(result.x.reshape(-1, 2), axis=1)
    if np.count_nonzero(radii < 0.58) != expected_central_count:
        raise RuntimeError(f'Changed structural branch at phi={phi}')
    return result.fun


if __name__ == '__main__':
    original = load_saved_case('phi_0p7')[0]
    lower = load_saved_case('phase_phi_0p7')[0]

    def difference(phi):
        return branch_energy(lower, phi, 1) - branch_energy(original, phi, 2)

    for sample in [0.65, 0.70, 0.72, 0.74, 0.75]:
        print(f'phi={sample:.2f}, V(G)-V(I)={difference(sample):+.7f}')
    crossing = brentq(difference, 0.72, 0.74, xtol=1e-7)
    print(f'phi={crossing:.6f}, kBT/(hbar omega)={1/crossing:.6f}')
