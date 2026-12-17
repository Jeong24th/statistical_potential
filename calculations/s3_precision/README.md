# Numerical precision of the strongest-pair classification in Table S3

The same 45,000 short-run gas configurations were used throughout. For each of
25 temperatures, runs A, B and C each contributed 600 configurations. Eleven
conditions use one evaluation per shot. The condition at $\sigma=0.15\,a_0$ averages
16 independent noise realizations per shot. Thus the 12 curves comprise
$45{,}000\times(11+16)=1{,}215{,}000$ classifications. Repeating a shot under
different conditions does not increase the number of independent gas samples.
The two loss tests use the same retained 54 particles. The independent controls
and the longer gas runs in Fig. S21 are outside this audit.

## What changed with arithmetic precision

Three extended-precision implementations agreed on both the strongest and
second-strongest pair and on the sign of the strongest pair in every case.
Compared with the local NumPy binary64 replay, two strongest pairs differed,
both at $\tau=0.44$ in run C. We list zero-based shot and particle indices.
Counts are attractive outcomes out of 1,800 for the indicated trial.

| Setting | Shot | Binary64 pair, sign | Extended pair, sign | Binary64 count | Extended count | Archived count |
|---|---:|---|---|---:|---:|---:|
| $f=0.8$, assigned $\tau=0.352$ | 52 | (0, 20), attractive | (20, 27), repulsive | 1033 | 1032 | 1032 |
| $\sigma=0.15\,a_0$, trial 7, seed 20261222 | 220 | (34, 41), attractive | (11, 41), attractive | 971 | 971 | 971 |

See the [two changes](changes.csv) and [80-digit pair rankings](cases_80.json).
The sole sign difference amounts to $1/1800$ and lies away from the relevant
crossing and maximum. The earlier archive preserves the pooled count at
$f=0.8$, so an individual historical sign for shot 52 cannot be inferred.
All 675 archived counts (27 evaluations at 25 temperatures) and all 900,000
entries in the archived sign arrays agree with the extended-precision results.
A separate file records 12 spot checks at $\tau=0.4$. Six baseline entries
overlap the arrays and six at $f=0.8$ supplement them. The strongest pair and
sign agree in all 12 checks. None concerns the disputed shot at $\tau=0.44$.
All 14 crossings across the 12 curves and all 12 maximum absolute changes
relative to the baseline, including zero for the baseline, are unchanged.
The three crossings at $f=1.1$ count once each. True and assigned temperatures
are two coordinates for the same crossing.

## Check the saved results

From the calculations directory, with Python 3.12 and NumPy, run

```text
python -B s3_precision/check_results.py
```

The [checker](check_results.py) reconstructs the counts and curves, checks
the archived signs and summaries, interpolates every crossing and verifies
the deeper checks. It reads the earlier `robustness.json` and `shot_precision_check.json`
from the repository or extracted calculation archive. Use `--robustness PATH` for another location.
This check uses saved decisions and needs no positions or matrix inversions.

- [Summary](summary.json), [per-trial counts](cells.csv), [curves](curves.csv) and
  [Table S3](table_s3.csv) give the audit at successive levels of aggregation.
- [Binary64](reference.npz) and [extended-precision](high_precision.npz) arrays
  use axes (27 settings, 25 temperatures, 1,800 shots). Each pair has code
  $55i+j$ for $i<j$ in the retained array. The extended file also gives
  the runner-up. [Replay metadata](reference.json) records run order and hashes.
- [Input hashes](inputs_sha256.json) cover the source archives. The replay
  verifies the realized coordinate streams before running the kernels.

## Numerical checks

For fixed input coordinates we recomputed the inverse and pair scores using
a two-component symmetric sweep, two-component Cholesky and four-component
Cholesky. Each component is binary64. The final rankings use the leading
components of the scores. The smallest relative gap between the top two
magnitudes was about $3.44\times10^{-7}$. Agreement concerns the selected
pairs and classification. It does not guarantee every weaker sign or establish
a uniform number of correct decimal places for the inverses.

A separate fixed-point Cholesky check with 210 fractional bits covered 3,742
distinct cases in the union of the [first selection](deep.csv) and
[expanded selection](deep_suspects.csv). This includes both discrepancies,
all relative pair gaps at most $10^{-4}$, large inverse entries and extrema
within each temperature and setting. [Ten cases](deep_80.csv), including both
discrepancies, were also checked with 256 fractional bits and a separate
80-decimal-digit inverse. A [component check](limb_diagnostic.json) compares
six scores from three difficult cases with their 80-digit values.

## Replay from the original positions

The original short-run files `robust_A.npz`, `robust_B.npz` and `robust_C.npz`
are available from the authors on request. Put them alongside `robustness.json`
from `verification/revision_followup` in one folder. In the authors' calculation
archive these inputs are already under `inputs/short`, the default for `--short`.
Use a **new private work directory outside the repository**. It will contain
copies of the inputs, realized coordinates and intermediate arrays.

```text
python -B s3_precision/replay_all.py --short PATH_TO_SHORT --work NEW_WORK_DIRECTORY --workers 7
```

The [driver](replay_all.py) was tested on Windows x64 with Python 3.12,
NumPy 2.4.4, mpmath, PowerShell 7.6 (pwsh, .NET 10) and an AVX2/FMA CPU.
Allow at least 2 GB of free disk space and leave Python assertions enabled.
The driver stages the files, regenerates the perturbations, runs the three
kernels and the deeper checks, then compares every extended-precision decision
and runner-up with the saved arrays. A different numerical library can change
the binary64 replay. The two discrepancies above refer to the saved replay.
