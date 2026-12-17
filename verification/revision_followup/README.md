# Supplementary calculations

Scripts and results supporting Supplementary Notes 3, 7 and 8, together with
additional lifting diagnostics and a historical sampling calculation for $N=3$.
The [calculation guide](../../calculations/README.md) gives commands for Figs. S7,
S21 and S23, including the exact formulas in Supplementary Note 10.
All units are oscillator units
(`hbar = m = omega = 1`, lengths in `a0`), as in the rest of the repository.

| Script | What it computes | Output |
|---|---|---|
| `mode_vs_phi.py` | Distance between the `V_total` minimum at inverse temperature `phi` and the zero-temperature mode (maximum of the ground-state probability density) for `N = 55`, as the root-mean-square displacement of the full configuration after optimal rotation, reflection and particle assignment (Hungarian algorithm). Inputs: `../low_temperature/data/configurations.json` and the `flat_limit['55']` positions in `../low_temperature/data/review_reference.json`. | `mode_vs_phi.json`, `mode_vs_phi.png`, `mode_vs_phi.pdf` (Fig. S6 data) |
| `n3_obtuse.py` | Historical estimate of the probability that three trapped fermions form an obtuse triangle, with and without Gaussian position noise. At finite positive temperature, the noiseless probability equals the probability of one attractive canonical pair force. Importance sampling uses `8e6` draws per temperature and the ground-state weight at zero temperature. | `n3_obtuse.json`, `n3_obtuse.png`, `n3_obtuse.pdf` (historical comparison) |
| `robustness_mc.py` | Replica-exchange Monte Carlo for `N = 55` on the 25-temperature ladder of `mc_ensemble/`, storing thinned configurations. Usage: `python robustness_mc.py <run_id> <init> <seed> [burn] [sweeps] [thin]`, where `<init>` is `random`, `crystal` or `mixed`. | `robust_<run_id>.npz` |
| `robustness_analyze.py` | Recomputes the probability that the strongest canonical bond of a shot is attractive after perturbing the stored configurations: Gaussian position noise, misassigned temperature, one missed atom. | `robustness.json`, `robustness.png`, `robustness.pdf` |
| `lifting_checks.py` | Numerical check of the four-particle lift in Fig. S17 (Note 7, Section 3). The unique three-dimensional decompositions from 80-digit forces converge to the planar canonical coefficients. Additional diagnostics include the `N = 55`, `phi = 2` lift of the refined configuration into 54 dimensions (coefficient deviation at 50 and 80 digits for `eta/eps^8 = 1, 0.3, 0.1, 0.03`), and the sign-ratio scan along the same lift family (`eta/eps^8` up to 300) plus a second random complement, showing that the sign pattern far from the plane is not universal. Input: `../low_temperature/data/configurations.json` (`phi_2_refined`). `--fast` skips the 80-digit `N = 55` evaluations. | `lifting_checks.json` |
| `mc_sampling_diagnostics.py` | Sampling diagnostics of the unperturbed stored shots: pooled `P_att(T)` compared with `robustness.json`, integrated autocorrelation time, effective sample size and standard error of `P_att` per temperature, run-to-run spread, the crossover `T_x`, and a 95% block-bootstrap interval for `T_x` (2000 replicates, block lengths 10, 20, 50). Usage: `python mc_sampling_diagnostics.py --shots <dir with robust_{A,B,C}.npz>`. | `mc_sampling_diagnostics.json` |
| `mc_sampling_diagnostics.py --long-runs` | Pooled crossing and individual crossings from the archived `mc_ensemble/out/N55_run{A,B,C}.npz` chains. Run `python mc_sampling_diagnostics.py --long-runs` to reproduce the pooled estimate 0.661 and its 95% block-bootstrap interval 0.653–0.671. | `long_run_crossing.json` |
| `shot_precision_check.py` | Binary64 versus 50-digit classification of the first and the worst-conditioned stored shot of each run at `k_B T/(hbar omega) = 0.4`, evaluated at the true temperature and at a temperature underestimated by 20%: condition number, identity and type of the strongest pair, number of weak-pair sign mismatches, largest coefficient error. The strongest pair and its type are the reproducible outcome; at condition numbers of order 1e16 the mismatch counts and small-coefficient errors depend on the BLAS/LAPACK build. Usage: `python shot_precision_check.py --shots <dir>`. | `shot_precision_check.json` |

For both datasets, the bootstrap resamples circular blocks independently within each run,
using the same block indices across all temperatures of that run. The 2.5th and 97.5th
percentiles of the first pooled intersections on heating give the interval for each block length (10, 20 or
50 stored samples, 2000 replicates each, NumPy random seed 834753).
The [short-run sensitivity check](../../calculations/imaging/README.md#temperature-assignment-in-table-s3)
also uses the last intersection in each bootstrap sample. Both choices
give 0.63–0.68 at the precision of Table S3. This resampling convention
does not select a subset of the observed crossings.

### Floating-point checks for the coldest shots

At true temperature 0.40 the most sensitive example at $f=0.8$ is run B,
zero-based index 16. The [archived check](shot_precision_check.json) uses
the literal 0.32 and estimates the condition number by the extreme
eigenvalue ratio. It gave about $1.5 \times 10^{16}$ and ten weak-pair
sign differences from a 50-digit inverse. Evaluating the assigned
temperature as 0.8 times 0.4 in binary64 gives 0.32000000000000006.
An independent evaluation with this input and a singular-value estimate
gave about $1.7 \times 10^{16}$ and 27 differences. Both versions agree
on the strongest pair and its sign. The condition estimate and the number
of weaker signs affected by rounding depend on the implementation.
The [separate check at 0.44](../../calculations/imaging/README.md#temperature-assignment-in-table-s3)
concerns a different shot in run C.

## Checking the crossings and radial densities

From the repository root, run `python -B verification/revision_followup/check_note8.py`.
The [script](check_note8.py) uses archived data and requires NumPy. It checks the
crossings in Table S3, the positions of the guides in Fig. S20 and the peak criterion
in [the ensemble analysis](../../mc_ensemble/README.md#radial-densities).
It extends the bandwidth comparison to individual runs as well as pooled data
(25 temperatures, two radii, four groups and three bandwidths).
It also repeats the two-particle separation test, comparing the numerical
cumulative sum and the analytic CDF on the same grid.
Add `--output FILE` for a detailed JSON report. The default run only prints a summary.

## Reproducing Table S3

The [precision audit](../../calculations/s3_precision/README.md) compares every
short-run classification across three extended-precision implementations.
The earlier checks of selected cold shots address conditioning and the signs of
weaker pairs. The full audit concerns the strongest pair and its sign.

The [original results](robustness.json) cover the unperturbed shots, noise widths
$0.01$, $0.03$, $0.10$ and $0.30$ in units of $a_0$, assigned temperature errors
and one missed atom. For the additional row at $0.15a_0$, see the
[imaging results](../../calculations/imaging/imaging_noise.json) and
[replay instructions](../../calculations/imaging/README.md). On the same 1,800 gas
shots per temperature, averaging 16 noise realizations per shot gives a crossing
of 0.650 and a maximum absolute probability change of 0.059 at $\tau=0.55$.
The gas-minus-control change in [Fig. S21(c)](../../calculations/comparison/paired.csv)
is a separate statistic.

Table S3 reports all crossings of one half on each pooled curve. We
interpolate between adjacent points in order of increasing true temperature.
For $f=1.1$, the pairs of true and assigned temperatures are 0.578 (0.636),
0.589 (0.648) and 0.606 (0.667). The original scalar `T_cross` in
[robustness.json](robustness.json) retains the first intersection for
compatibility. Use [the full list](../../calculations/imaging/s3_crossings.json)
for temperature offsets. The [replay](../../calculations/imaging/README.md#temperature-assignment-in-table-s3)
also tests the increase from 893 to 908 of 1800 between 0.58 and 0.60.
The simultaneous 95% interval for this probability change includes zero.

The three robustness runs used for Table S3 were `A random 11`, `B crystal 22`, `C mixed 33`
with `burn = 3000`, `sweeps = 6000`, `thin = 10` (600 stored configurations per temperature and run).
The `.npz` files are not stored in the repository (about 13 MB each); `robustness.json` contains
the pooled results. The stored shots used for `robustness.json`, `mc_sampling_diagnostics.json` and
`shot_precision_check.json` are available from the authors on request. The table gives their SHA-256 checksums.

| File | SHA-256 |
|---|---|
| `robust_A.npz` | `eb7e6cfd397d06e0948ca88a2b3f4c2b874597471f13ad51db5a3dec547fa58e` |
| `robust_B.npz` | `ef1fab36d736aee63dfb3fa20108c8ed83dfc94bec995c71afed949b29709029` |
| `robust_C.npz` | `8a153f28f287876caef3fc4abd0d8202ded475add11be56fbee3a4e70e9572af` |

Requirements: the pinned environment of `../low_temperature/requirements.txt` (NumPy, SciPy, mpmath) plus
matplotlib for the figures. Run each script from any working directory; paths are resolved
relative to the script location.
