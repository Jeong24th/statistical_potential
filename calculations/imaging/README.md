# Imaging noise for 55 trapped fermions

Use the archived classifications in [imaging_signs.npz](imaging_signs.npz)
to reproduce the comparison and its confidence bands without the raw
coordinates. From the repository's calculations directory, run
`python -B comparison/compare.py`, `python -B comparison/paired.py` and `python -B comparison/plot.py --out figures`.

Reclassifying individual images requires the three original coordinate
files. The [simulation instructions](../../verification/revision_followup/README.md)
give the run parameters and SHA-256 checksums. The original files are
available from the authors. Place them alongside robustness.json under
`verification/revision_followup/` or supply `--input DIR` to both imaging
scripts. The reference run used Python 3.12.

The input directory should contain `robust_A.npz`, `robust_B.npz`, `robust_C.npz` and
`robustness.json`. The script reads the three stored runs, verifies all
25 unperturbed probabilities and the two previous noise curves at 0.10
and 0.30 against the JSON, then computes the new 0.15 curve. All coordinate
standard deviations are in oscillator lengths.

The new curve averages 16 independent realizations of Gaussian error on
each Cartesian coordinate of each shot, with one PCG64 stream per
realization (seeds 20261216 through 20261231). Every realization uses
the same 600 shots from each of three runs at each temperature. To estimate
the half crossing, linearly interpolate the first pair of adjacent
probabilities bracketing one half in ascending temperature order. To
estimate the largest change, take the maximum absolute difference between
the averaged curve and the unperturbed curve on the 25-point grid.

- `imaging_noise.json` records input checksums, counts by temperature
  and run, and the two statistics for each realization and their averaged
  curve. Dispersion across realizations describes imaging noise conditional
  on these shots. It excludes uncertainty from finite ensemble sampling.
- `imaging_signs.npz` stores the temperature grid `temps` and the seed
  vector `seeds`. True means that the strongest canonical bond is attractive.
  The arrays `base`, `noise010` and `noise030` have axes (temperature,
  run A/B/C, stored shot). The array `noise015` has an additional leading
  realization axis. For block resampling, keep all realizations for a
  given shot together and preserve the order of shots within each run.

For the paired analysis in Fig. S21(b,c), run `python -B comparison/paired.py`
from the calculations directory. The same shot index identifies the original
gas configuration and all 16 noisy versions. The [control pairs](../comparison/control_pairs.csv)
preserve both outcomes for each control in a four-cell count table per temperature.
See the [calculation guide](../README.md) for the bootstrap and the raw replay.
