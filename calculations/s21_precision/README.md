# Full precision check for Fig. S21

We checked every long-run gas shot and both observations of each independent
control at all 25 temperatures. The two observations share the same positions
before addition of independent Gaussian errors of standard deviation
$0.15\,a_0$ to each coordinate. The **1,225,000 classifications** comprise
225,000 gas shots and two evaluations of 500,000 controls. The short gas runs
in panels (b,c) were checked in the [Table S3 audit](../s3_precision/README.md).

## What changed

| Data | Evaluations | Different strongest pair | Different sign | Both | Sign discrepancies after the original corrections |
|---|---:|---:|---:|---:|---:|
| Long-run gas | 225,000 | 0 | 0 | 0 | 0 |
| Control before noise | 500,000 | 7 | 7 | 6 | 0 |
| Same control after noise | 500,000 | 11 | 10 | 9 | 0 |

Differences refer to a replay of the initial binary64 calculation on the same
positions. Of 20 distinct classifications affected, 15 changed both pair
and sign, three changed only the pair, and two changed only the sign.
The [original screen](../control/README.md) checked 1,968 controls before
and 1,899 after noise and had already corrected all 17 sign changes.
The largest net change per temperature was one count in 20,000 (0.00005).
At $\tau=0.44$, two opposite corrections canceled before noise.

Two changes of pair fell outside the original screen. Both were exchanges
of first and second place between pairs of the same sign. Indices start at zero.

| Observation | $\tau$ | Shot | Binary64 | Extended precision | Sign in both |
|---|---:|---:|---|---|---|
| Before noise | 0.40 | 5617 | (20, 51) | (22, 51) | attractive |
| After noise | 0.48 | 11691 | (14, 40) | (5, 43) | repulsive |

The sign determines the indicator in Fig. S21. The original screening
captured every sign correction in these samples. Analyses of pair identity
also need to consider near ties between pairs of the same sign.

## Check the released data

From the calculations directory, with the [listed dependencies](../requirements.txt), run

```text
python -B s21_precision/check_results.py
```

The [checker](check_results.py) uses the saved classifications. It verifies
the counts and paired transitions and recomputes the simultaneous 95% bands
using 10,000 replicates at each block length (10, 20, 50). For panel (a) the
long-run difference excludes zero at 24 of 25 temperatures. For panels (b,c),
the paired differences before noise, after noise and their change exclude zero
at 22, 23 and seven temperatures. All these numbers hold for each block length.
The values and interval endpoints agree with the original figure tables.

- [All 75 temperature and ensemble combinations](all_temperatures.csv),
  [20 affected cases](controls_changes.csv) and [paired counts](joint.csv).
  In the latter, 0 is repulsive, 1 attractive, and the first digit specifies
  the outcome before noise.
- [Gas summary](gas_result.json), [control summary](controls_result.json),
  [figure data](fig_s21.csv) and [band checks](bands.json).
- [Gas baseline](gas_base.npz), [control baseline](baseline.npz),
  [gas decisions](gas_high.npz) and [control decisions](controls_high.npz).
  Pair codes are $55i+j$ for $i<j$. Arrays use temperature and then shot,
  concatenating gas runs A, B, C in that order. Baseline arrays have an extra
  first axis of length one for the gas or two for controls (before, after).
- [Gas](gas_fixed.csv) and [control](controls_fixed.csv) independent checks.
  The signed gap is the strongest attractive magnitude minus the strongest
  repulsive magnitude, divided by the larger magnitude.

## Numerical method and provenance

For each fixed binary64 coordinate set we rebuilt the kernel and the scores
$r_{ij} K_{ij}(K^{-1})_{ij}$ using three methods. A symmetric sweep and
a Cholesky factorization used two binary64 components per number. A second
Cholesky implementation used four. All three agreed on the leading two
pairs and the sign of the winner throughout. The ranking compares the leading
components of the scores. The smallest relative gap between the two largest
magnitudes was about $1.98\times10^{-9}$. This tests numerical classification
on these positions. It gives no guarantee on every weaker sign or on the
trajectory under a change of sampling precision.

A separate fixed-point factorization with 210 fractional bits checked 4,587
cases, including all previously screened controls, all changes, gaps between
the two largest magnitudes at most $10^{-4}$ in relative terms, and extrema
within each temperature and group. Of these, 28 cases including all 20 changes
were further checked with 256 fractional bits and a separate 80-digit inverse.

The original long runs stored seven observables per shot. We reconstructed
the positions from the original initializations and seeds (A mixed 1001,
B random 2002, C crystal 3003), with 5,000 adaptation sweeps followed by
30,000 measurement sweeps, thinning by ten and a swap round every two
sweeps. All 1,575,000 stored values matched bit for bit, as did the proposal
widths and acceptance and swap rates. [Run A](long_replay/matchA.json),
[run B](long_replay/matchB.json) and [run C](long_replay/matchC.json)
record the comparisons. The [coordinate hashes](gas_input.json) describe
the reconstructions. The historical files contain no coordinate digests.

For controls we used the [original seeds and radial sampler](../control/README.md).
The [input checks](controls_input.json) record the realized positions and noise
by hash. Historical control records contain counts, screening diagnostics and
indices of corrected signs. We reconstructed the original individual decisions
by rerunning binary64 and applying those corrections. The high-precision signs
agree with all one million reconstructed decisions and with the four archived
joint counts at each temperature, 100 cells in all.

## Replay from the sampler

The optional [full replay](replay_all.py) uses the public sampler bundled here
and the [Table S3 kernels](../s3_precision/replay/). Run from the calculations
directory. Choose a **new private directory outside the repository** with
at least 2 GB free for coordinates and intermediate arrays.

```text
python -B s21_precision/replay_all.py --work NEW_DIRECTORY --workers 4
```

The long-run NPZ archives are found in `mc_ensemble/out` in the repository
or `inputs/long` in the extracted calculation archive. To specify the directory,
use `--long PATH`. The standard NumPy sampler can take hours. If the three
verified reconstruction files `N55_runA.npy`, `N55_runB.npy` and
`N55_runC.npy` are already available, use `--coordinates PATH` to reuse them.
Both modes check the input hashes and recompute all seven observables per shot.
The supplied-coordinate path skips trajectory generation and acceptance tests.
The full calculation needs Python 3.12, the pinned packages, PowerShell 7.6
with .NET 10, and an x64 AVX2/FMA CPU. The reference calculations used
Windows x64. Numerical libraries and hardware can change a Monte Carlo
trajectory or binary64 decisions. The replay stops if the reference checks fail.
