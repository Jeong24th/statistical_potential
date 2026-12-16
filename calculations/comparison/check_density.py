"""Independent validation of the canonical radial CDF via the oscillator heat kernel.

The Newton recurrence for the partition function suffers severe cancellation,
so work with 520 decimal digits. This check uses no single-particle cutoff and
does not use the oscillator wavefunctions in the sampler.
"""
from pathlib import Path
import sys
import json
import mpmath as mp
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "control"))
from control import TEMPS, N, occupations, radial_table

def exact_cdf(T, radii):
    with mp.workdps(520):
        phi = 1 / mp.mpf(str(T))
        # z_k = Tr exp(-k beta h) for the 2D isotropic harmonic oscillator
        z = [mp.mpf(0)] + [(2*mp.sinh(k*phi/2))**-2 for k in range(1, N+1)]
        Z = [mp.mpf(1)]
        for n in range(1, N+1):
            Z.append(mp.fsum((-1)**(k-1)*z[k]*Z[n-k] for k in range(1, n+1))/n)
        w = [(-1)**(k-1)*z[k]*Z[N-k]/(N*Z[N]) for k in range(1, N+1)]
        a = [mp.tanh(k*phi/2) for k in range(1, N+1)]
        return np.array([float(1-mp.fsum(p*mp.exp(-q*mp.mpf(str(r))**2)
                      for p,q in zip(w,a))) for r in radii])

def main():
    rows = []
    radii = np.arange(1,33)/4.
    for T in TEMPS:
        r, F, _, _ = radial_table(occupations(T)[0])
        exact = exact_cdf(T, radii)
        err = float(np.max(np.abs(exact - np.interp(radii, r, F))))
        assert err < 1e-10, (T,err)
        rows.append(dict(T=T, max_absolute_error=err))
    print("Largest absolute CDF difference:", max(row['max_absolute_error'] for row in rows))
    HERE.joinpath("cdf_check.json").write_text(json.dumps(
        dict(radii=radii.tolist(), results=rows),indent=2)+"\n")

if __name__ == "__main__":
    main()
