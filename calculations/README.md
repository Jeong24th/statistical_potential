# Shell minima and single-shot probabilities

This directory provides the calculations behind Supplementary Notes 3, 8 and 10 of *Attractive statistical forces and Pauli crystal formation in trapped Fermi gases*. Energies are in units of $\hbar\omega$ and distances in units of $a_0$.

The reduced temperature $\tau=k_{\rm B}T/(\hbar\omega)$ is denoted by $\alpha$ in Ref. [26]. The files `shells/shell_minima.json` and `shells/pair_minima.json` store the inverse temperature $\varphi=1/\tau$ as a fraction in `phi`. The independent Ref. [26] search and `triangle/exact.csv` use `t` for $\tau$. The control and comparison CSVs use `T`.

## Reproduce the figures

From the repository root, use Python 3.12 in a fresh environment. These commands use the saved shell coordinates and shot classifications for Figs. S7 and S21, and the exact probability for Fig. S23. They need no external data files. The output PDFs are in `calculations/figures/`.

~~~bash
cd calculations
python -m pip install -r requirements.txt
python -B comparison/plot.py --out figures
python -B triangle/triangle_exact.py --out figures --csv triangle/exact.csv
~~~

Run the remaining commands from `calculations/`. Regenerating results overwrites the corresponding local tables, so use a fresh checkout for comparisons.

## Check the saved results

Run `python -B check_results.py` for a read-only check with NumPy. It compares the analytic curve to the stored quadrature, the two shell searches to each other, and the comparison tables to the saved classifications. It also checks the plotting script hashes in the low-temperature audit manifest. The commands below repeat the numerical work.

## Locating each result

| Question | Results | Main check |
|---|---|---|
| Exact obtuse probabilities at $N=3$ | [Analytic values](triangle/exact.csv) | [Full determinant quadrature](triangle/quadrature.json) |
| Shell populations at $N=15$ | [Collective](shells/shell_minima.json) and [pair-additive](shells/pair_minima.json) | [Starting configurations, stability and shell gaps](shells/README.md) |
| Ref. [26], Eq. (8) and Fig. 4 | [Search](ref26_audit/analysis/search.json) and [scale and force tests](ref26_audit/analysis/shape_test.json) | Independent minima, force residuals, energy bounds and [additional temperatures](ref26_audit/analysis/additional_temperatures.json) |
| Competing minima at $N=21$ | Third case in [shell minima](shells/shell_minima.json) | Potential difference and ratio of peak densities |
| Independent positions at $N=55$ | [Long runs](comparison/difference.csv) and [paired imaging analysis](comparison/paired.csv) | [Sampling and high-precision tests](control/README.md) |
| Temperature assignment in Table S3 | [All crossings and simultaneous intervals](imaging/s3_crossings.json) | [Signs](imaging/s3_f11_signs.npz) and [verification](imaging/s3_crossings.py) |
| Numerical precision of Table S3 | [12 rows](s3_precision/table_s3.csv) and [two pair changes](s3_precision/changes.csv) | [Full audit and replay](s3_precision/README.md) |
| Numerical precision of Fig. S21 | [All temperatures](s21_precision/all_temperatures.csv) and [20 changed cases](s21_precision/controls_changes.csv) | [Methods and verification](s21_precision/README.md) |
| Imaging resolution and postselection | [Noise curves](imaging/imaging_noise.json) and [shot yield](comparison/statistics.json) | [Imaging protocol](imaging/README.md) and [precision audit](imaging/imaging_audit.json) |

The columns for temperature use $\tau=k_{\rm B}T/(\hbar\omega)$. The [paired comparison](comparison/paired.csv) measures the effect of imaging noise using the same configurations in both conditions.

## Checking Eq. (8) against Fig. 4 of Ref. [26]

We compare the pair model in [Ciftja and Batle, Eq. (8)](https://arxiv.org/abs/2109.03968) with the configurations plotted in their Fig. 4. For the shape comparison the code subtracts the centroid and optimizes the scale independently at each temperature. The residual force and energy comparisons apply to those digitized shapes. They do not identify the cause of the difference.

~~~text
python -B ref26_audit/check.py
python -B ref26_audit/analysis/search.py
python -B ref26_audit/analysis/shape_test.py
python -B ref26_audit/analysis/additional_temperatures.py
~~~

The first command uses only the Python standard library. It evaluates an explicit $5+10$ configuration and a conservative lower bound for shapes within 1% relative RMS displacement of the digitized markers. It uses a Gershgorin bound on the matrix eigenvalues. The full shape test computes the eigenvalues directly and gives a tighter bound.

The second command runs a separate BFGS search with 480 starts per temperature. Compare its `search.json` minima at $\tau=1.5,2.0$ with the 1200-start L-BFGS-B results labelled `Eq8` in `shells/pair_minima.json`. The third command reads the regenerated minima and four coordinate CSVs. In `shape_test.json`, `energy` is the energy after centering and optimizing the overall scale, `relative_force` is the residual force norm divided by the trap force norm, and `lower_010` is the 1% lower bound over all scales. The bound concerns the plotted shapes and their immediate neighborhoods. It does not establish a global minimum.

The fourth command adds 480 BFGS starts at $\tau=0.5$ and reads the existing search at $\tau=3.0$. At $\tau=0.5$ the lowest $1+5+9$ solution found lies $0.060806$ above $5+10$. At $\tau=3.0$ the plotted and lowest shell populations agree. The energy after optimizing the plotted scale is $19.934631$, compared with $19.783301$ for the lowest solution found.

In `additional_temperatures.json` the `figure4` rows compare the mean squared radii about the centroid at $\tau=1.5,2.0,3.0$. The two copies of the plot give ratios $1:1.3333:2.0000$ on their common axes. The Eq. (8) minima give $2.360$, $2.228$ and $1.973$ in units of $a_0^2$. The field `relative_log` is the residual force norm divided by the trap force norm for the logarithmic model at its own optimal scale. A small value tests force balance only. It establishes neither stability nor the origin of the plotted configurations.

The two sets of coordinates come from copies of the same figures. To repeat the optional extraction, save the [NSF PDF](https://par.nsf.gov/servlets/purl/10187371) and [arXiv PDF](https://arxiv.org/pdf/2109.03968) as `ref26_audit/sources/nsf_10187371.pdf` and `ref26_audit/sources/arxiv_2109.03968.pdf`. Compare their SHA-256 hashes with `ref26_audit/analysis/extraction.json`. Run `python -B ref26_audit/analysis/extract_fig4.py` with PyMuPDF 1.28.0 and NumPy before the four commands above. This regenerates the marker centers for Figs. 4 and 5 from page 6.

## Exact triangle probability and Fig. S23

To check the analytic curve against numerical integration, run

~~~text
python -B triangle/quadrature.py
python -B triangle/triangle_exact.py --out figures --csv triangle/exact.csv
~~~

The first command integrates the distribution of the Jacobi shape ratio for ten temperatures using the angular average of the full determinant. The second uses $q=e^{-\varphi}=e^{-1/\tau}=e^{-\hbar\omega/(k_{\rm B}T)}$, evaluates Eqs. (S32) and (S33) directly and draws Fig. S23. The column `t` is the reduced temperature, and localization widths are in units of the oscillator length. Neither command needs Monte Carlo data.

## Check the comparison of correlated and independent positions

To recompute the tables and simultaneous bands from the archived signs and independent counts, run

~~~text
python -B comparison/compare.py
python -B comparison/paired.py
python -B comparison/plot.py --out figures
~~~

Use the long runs to estimate the difference between ensembles without added noise. To isolate the effect of noise, use the paired short runs in panels (b) and (c).

### Numerical precision in Table S3

Run `python -B s3_precision/check_results.py` from this directory to rebuild all 12 curves from the saved classifications. Three extended-precision calculations agreed in all 1,215,000 evaluations of 45,000 short-run shots. The local binary64 replay differed in two strongest pairs and one sign. Extended precision reproduced all 675 archived counts and all 900,000 entries in the archived sign arrays, preserving the 14 crossings and 12 maximum absolute changes. See the [numerical methods and full replay](s3_precision/README.md).

### Temperature assignment in Table S3

Run `python -B imaging/s3_crossings.py` from this directory. The script checks all six crossings across the four temperature offsets. It also reproduces the simultaneous interval for the small rise at $f=1.1$ from the archived classifications. See the [method and replay instructions](imaging/README.md#temperature-assignment-in-table-s3).

### Numerical precision in Fig. S21

Run `python -B s21_precision/check_results.py` to verify the saved classifications and repeat the bootstrap. The [full audit](s21_precision/README.md) covers 225,000 long-run gas shots and 500,000 independent controls, each control evaluated before and after noise. All 17 sign corrections were already included in the original analysis. Two controls outside the initial screen changed strongest pair without changing sign. All 100 joint counts and all figure estimates and band endpoints were reproduced.

### Paired analysis for Fig. S21

* **Panel (a).** [Long-run probabilities](comparison/difference.csv) use 9,000 gas shots and 20,000 independent controls per temperature. At $\tau=1$, subtracting the unrounded probabilities gives $-0.18969444\ldots$, reported as $-0.190$.
* **Panel (b).** [Paired estimates](comparison/paired.csv) use the same 1,800 short-run gas configurations and the same 20,000 control configurations before and after adding independent Gaussian coordinate errors of width $0.15a_0$. The `F0`, `F015`, `ind0` and `ind015` columns give the two probabilities at both widths. `D0` and `D015` are $\Delta_\sigma=P_{\rm F}-P_{\rm ind}$ without and with noise.
* **Panel (c).** `change` gives $\Delta_\sigma-\Delta_0$ with its own 95% simultaneous band over the 25 temperatures. Each `*_lo` and `*_hi` pair bounds its own curve. At $\tau=1$, the matched difference moves from $-0.18558$ to $-0.12988$, a change of $+0.05570$ with band $[0.01981,0.09160]$. At $\tau=0.67$ it moves from $+0.02659$ to $+0.01219$, a change of $-0.01441$ with band $[-0.05030,0.02149]$. The sign of the change is unresolved there.

The [gas classifications](imaging/imaging_signs.npz) pair each `base` indicator with the mean of 16 `noise015` indicators for that shot. The [control counts](comparison/control_pairs.csv) record the two outcomes on each control configuration with one noise draw. In `n01`, for example, the original strongest bond was repulsive and the perturbed one attractive. Both marginal totals must match the high-precision corrected control CSVs. The four joint counts retain the pairing needed to resample both outcomes together.

In each of 10,000 replicates we draw circular blocks within each gas run using the same time indices across temperatures and noise conditions. At each temperature we independently draw 20,000 control pairs from the four empirical frequencies using a multinomial distribution. We form the change inside each replicate. For each of the three curves we take the 95th percentile of the maximum absolute centered deviation across the temperature grid. [Block-length checks](comparison/paired_statistics.json) use 20 shots for the figure and repeat with 10 and 50. All three choices give a half-width of 0.036 for the change to three decimals and exclude zero at the same seven temperatures.

The [separate noisy estimate](comparison/difference_noise.csv) from `compare.py` has the same noisy point estimates. Its marginal bootstrap uses a separate random stream, so the band endpoints can differ slightly. Fig. S21(b,c) uses `paired.csv` exclusively. The gas-only sensitivity in Table S3 compares the short runs with their own baseline. None of these bands accounts for experimental calibration uncertainty.

## Repeat the searches and control calculations

The shell searches and independent controls use the seeds recorded in the scripts. The long gas runs are already in [mc_ensemble/out](../mc_ensemble/out/). The command with the long-run path checks the original SHA-256 sums and extracts their strongest-bond signs. To preserve the exact bytes of the archived results, run the commands in a separate checkout.

~~~bash
python -B shells/shell_minima.py
python -B control/control.py --workers 3
python -B control/refine.py --workers 3
python -B control/validate.py
python -B control/audit.py
python -B comparison/check_density.py
python -B comparison/compare.py --long-runs ../mc_ensemble/out
python -B comparison/paired.py --rebuild-controls --workers 3
python -B comparison/plot.py --out figures
~~~

The `--rebuild-controls` option regenerates all paired counts from the original seeds and recomputes the screened classifications at high precision. Running `python -B comparison/paired.py` alone uses the saved counts and sign arrays.

The long runs contain 3000 saved observations at each temperature in each of three chains. The fifth column of the archived observations records the strongest canonical bond sign. Each short run contains 600 coordinate sets per temperature. Input hashes are recorded in [long_run_inputs.json](comparison/long_run_inputs.json) and [imaging_noise.json](imaging/imaging_noise.json).

The independent CDF check uses a 520-digit canonical partition-function recursion with the oscillator heat kernel. It compares the radial cumulative probability at 32 radii for each temperature with the oscillator-state calculation. The largest absolute discrepancy was below $4.1\times 10^{-14}$ at those nodes. This check is separate from the grid refinement test in control/validation.json.

For detection efficiency $\eta$, the complete-shot probability is $\eta^{55}$ under independent losses and fixed initial atom number, with no false detections. At $\eta=0.95$ the mean loss is 2.75 atoms and the expected yield is 59.54 complete images per 1000 successful preparations. The field `shots_per_1000` in [statistics.json](comparison/statistics.json) gives the inverse planning calculation, about 16,796 preparations for 1000 complete images.

## Optional imaging replay from raw coordinates

The [archived sign arrays](imaging/imaging_signs.npz) suffice for the noisy probabilities and bootstrap. Only the coordinate-level replay requires the three short-run files `robust_A.npz`, `robust_B.npz` and `robust_C.npz`. The original shots are available from the authors. The [generation commands and checksums](../verification/revision_followup/README.md) identify the runs. Place the files alongside `robustness.json` in `verification/revision_followup/`, or pass `--input DIR` with the directory holding all four files.

~~~bash
python -B imaging/imaging_noise.py
python -B imaging/audit_imaging.py --workers 2
python -B comparison/compare.py
python -B comparison/paired.py
~~~

The [imaging protocol](imaging/README.md) describes the noise draws, the short-run baseline, and the saved arrays. The 16 noise draws for each image remain together during resampling.