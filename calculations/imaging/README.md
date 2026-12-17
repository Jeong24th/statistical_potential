# Measurement errors for 55 trapped fermions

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
the same 600 shots from each of three runs at each temperature. Table S3 uses the unique crossing of the averaged
curve. The original JSON retains a first crossing per realization for
reproducibility. Counting all intersections gives 22 in the 16 realizations,
spanning 0.614 to 0.680. Three realizations have multiple crossings. To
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

## Temperature assignment in Table S3

Run `python -B imaging/s3_crossings.py` from the calculations directory.
The [classification file](s3_f11_signs.npz) holds 45,000 Boolean outcomes at
$f=1.1$, indexed by temperature, run and shot. It also holds the original
pooled counts for $f=0.8,0.9,1.2$. The baseline comes from
[imaging_signs.npz](imaging_signs.npz). The script checks the
[full result](s3_crossings.json) without the original coordinates.

The true temperature determines the equilibrium sample. Only the classifier
uses the assigned temperature $f\tau$. We linearly interpolate all intersections
of the pooled curve with one half. At $f=1.1$ the counts are 1018, 893, 908
and 882 out of 1800 at $\tau=0.55,0.58,0.60,0.62$. The crossings are downward,
upward and downward on heating. The three corresponding pairs of true and
assigned temperatures are 0.578 (0.636), 0.589 (0.648) and 0.606 (0.667).
All three assigned values lie in the unperturbed short-run interval
0.63–0.68. The maximum absolute probability change, 0.084, is a property
of the whole curve. No choice of crossing enters that statistic.

The unperturbed short-run curve has one crossing (0.639). Bootstrap curves
can have more than one. Replaying the original 2000 draws per block length
(seed 834753), 400 of the draws with 20-shot blocks have distinct first
and last intersections. Taking the first gives [0.632653, 0.679000] and
taking the last gives [0.633000, 0.681380] for the percentile intervals.
Both round to 0.63–0.68, as do the results for blocks of 10 and 50. All
six assigned crossings lie inside both unrounded intervals at every block
length. This comparison alone does not establish equivalence.

The rise from 0.58 to 0.60 is 15/1800 = 0.0083. The three run-level changes
in counts are −2, −1 and +18. We resample circular blocks independently in
each run using the same indices for every temperature and for both classifiers.
For each of 20,000 replicates, we subtract the 24 observed adjacent
probability differences from their bootstrap counterparts at $f=1.1$.
The 95th percentile of the largest absolute centered difference in each
replicate gives a common half-width. With 20-shot blocks the simultaneous
95% interval for the rise is [−0.0367, 0.0533]. The 10- and 50-shot checks
also include zero. The data do not establish a reversal. The simultaneous
band covers the 24 adjacent differences at this factor only. The JSON also
gives pointwise intervals and descriptive first and last crossing percentiles
for sensitivity checks. The random stream is PCG64, seed 20261217, in
block-length order 10, 20, 50.

With the original runs, use `python -B imaging/s3_crossings.py --input DIR`.
The directory must contain the three coordinate files and `robustness.json`.
The code checks the coordinate hashes, reclassifies every shot for $f=1.1$
and checks the pooled counts at all four offsets and the baseline against
the archived probabilities.

A separate binary64 replay at $f=0.8$ and $\tau=0.44$ gave 1033 instead
of the archived 1032 attractive shots. Run C, zero-based shot 52, is
sensitive to rounding. At assigned temperature 0.352 both a 50-digit
inverse and a fixed-point calculation with 210 fractional bits classify
the strongest pair as repulsive, consistent with the archived count.
The optional replay checks this shot at 210 bits. It is outside the
crossing bracket and does not set the maximum absolute change.

The [full precision audit](../s3_precision/README.md) extends that check to all
27 evaluations per shot across the 12 rows. The second pair discrepancy
occurred for run C, shot 220, in trial 7 at $\sigma=0.15\,a_0$ and
$\tau=0.44$. Both pairs were attractive, so the trial count stayed at 971
out of 1800. All 675 extended-precision counts match the earlier archive.
