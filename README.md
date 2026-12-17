# Exact equilibrium configurational mapping of an ideal Fermi gas

Reproducibility code for *Attractive statistical forces and Pauli crystal formation in trapped Fermi gases*. [arXiv:2605.12043](https://arxiv.org/abs/2605.12043)

The mapping of equilibrium configurational statistics is exact for ideal fermions in any external potential when expressed through the exact one-particle thermal kernel. It preserves the equilibrium configurational distribution and partition function; it does not assert equivalence of classical trajectories and quantum time evolution. The calculations here use harmonic confinement, whose kernel is known in closed form and gives the canonical pair-force decomposition after the one-body trap factors are separated. A kernel approximation gives an approximate mapping.

## Main-text figures

- `main_fig_N3_schematic.py` — geometric sign criterion for the canonical $N=3$ force decomposition (Fig. 1).
- `main_fig_N6_combined.py` — one-body density, negative log conditional density, effective-potential minimum, and dominant forces for $N=6$ (Fig. 2).
- `verification/low_temperature/plot_force_figures.py` — both panels of Fig. 3 from the archived refined $N=55$, $\varphi=2$ configuration and its 80-digit pair forces. The same command produces Figs. S9 and S16.
- `melting_analysis.py` — two-panel $N=55$ temperature scan with shared structural-regime shading (Fig. 4), complementary SI diagnostics, and the $N=6$ comparison.
- `phase_diagram.py` — sign of the strongest canonical pair force at each of the 702 sampled configurations (Fig. 5). All 162 samples in the three coldest columns use extended-precision results. [Grid, coordinates, precision checks and plotting instructions](verification/figure5/README.md)

`vtotal_minimize.py` and `strongest_bond.py` run independent binary64 minimizations for comparison. Run `python melting_analysis.py 55` for Fig. 4, the right panel of Fig. S10 and Fig. S12. Run `python melting_analysis.py 6` for the left panel of Fig. S10 and the data plotted in Fig. S11. On a fresh checkout this command computes and caches the six-particle scan. In the supplement, the small radii in Fig. S11(b) are labeled as numerical residuals.

The N = 55 cache uses the archived 80-digit pair forces rounded to binary64, including the refined coordinates at φ = 2, 2.5 and 3. At φ = 0.70, the N = 55 results in Figs. 4, S6, S10 and S12–S15 use the lower minimum found in the independent Fig. 5 search (V = 225.5349463). Fig. 5 already used this configuration. The three coldest Fig. 4 points and both Fig. 3 panels (φ = 2) use refined coordinates. [Low-temperature verification data and commands](verification/low_temperature/README.md)

## Supplementary figures and diagnostics

- `sm_1body.py` — one-body densities for both panels of Fig. S1.
- `sm_density.py` — negative logarithm of the conditional ground-state density for both panels of Fig. S2.
- `sm_multiN.py` — force networks and dominant bonds across closed shells (Figs. S3 and S4).
- `sm_rmin_multiN.py` — innermost-particle radius across particle numbers (Fig. S15).
- `sm_shell_radii_and_histogram.py` — shell-radius comparison (Fig. S5).
- `sm_shell_radii_vs_temp.py` — additional shell-radius diagnostics versus temperature.
- `sm_temperature.py` — temperature evolution of the $N=6$ canonical forces (Fig. S8) and an independent binary64 search for $N=55$ dominant bonds.
- `verification/low_temperature/plot_force_figures.py` — published $N=55$ dominant bonds at four temperatures (Fig. S9) and distance-binned attractive and repulsive pairs at $\varphi=2$ (Fig. S16).
- `sm_structural_transition.py` — $N=55$ structural order parameter and representative configurations (Figs. S13 and S14). The default reads the archived scan, and `--search` repeats the original multistart calculation with the additional Fig. 5 candidate at φ = 0.70.

## Ensemble Monte Carlo

The `mc_ensemble/` directory contains the Metropolis sampler with replica exchange
described in Methods ("Ensemble Monte Carlo") and Supplementary Note 8. It includes
the recorded observables for the N=55 and N=6 runs and the scripts
for Figs. S19 and S20. The three long N=55 runs give a pooled crossover at
$k_{\rm B}T_\times/(\hbar\omega)=0.661$ (95% block-bootstrap interval 0.653–0.671).
The radial densities show no resolved second peak across the structural level crossings.
See the [peak criterion and the Fig. S20 guides](mc_ensemble/README.md#radial-densities).
The separate robustness runs have an unperturbed pooled crossover of 0.639
(Table S3). For a 10% overestimate of the temperature, the assigned crossings
are 0.636, 0.648 and 0.667. All lie in the short-run baseline interval 0.63–0.68.
The [test of the intervening rise](calculations/imaging/README.md#temperature-assignment-in-table-s3)
gives a simultaneous 95% interval of [−0.0367, 0.0533] for the change of +0.0083.
See [ensemble runs](mc_ensemble/README.md) and
[robustness checks](verification/revision_followup/README.md).

The [Table S3 precision audit](calculations/s3_precision/README.md) covers
1,215,000 classifications of the same 45,000 gas shots. Three extended-precision
calculations agreed. Two strongest pairs and one sign differed from a local
binary64 replay. All 675 archived counts, 14 crossings and 12 maximum absolute
changes were reproduced. Run `python -B calculations/s3_precision/check_results.py`
to check the saved results without the original coordinates.

The [Fig. S21 precision audit](calculations/s21_precision/README.md) covers
all 225,000 long-run gas shots and the same 500,000 independent controls
before and after imaging noise. The original screening captured all 17 sign
corrections. Two further changes of strongest pair outside the screen left
the signs unchanged. Run `python -B calculations/s21_precision/check_results.py`
to check the saved decisions and reproduce the simultaneous bands.

## Supplementary Note 7 checks

Supplementary Note 7 has five sections: definition and sign convention;
self-stresses and the count of free parameters; characterization by continuation
across dimension; minimum-norm comparison and cluster separability; and the
collinear limit and one-dimensional log-gas.

At an affinely independent configuration in $N-1$ dimensions, the pair distances
are locally independent and the signed central forces are the corresponding
distance derivatives of the statistical potential. At finite positive
temperature the Gaussian kernel matrix is positive definite for distinct
positions. Those derivatives therefore have the same limit along every lift to
a given planar configuration of distinct particles.

- The N = 55 canonical/minimum-norm comparison (Table S2, Section 4) is reproduced by
  `verification/low_temperature/review_checks.py self-stress`.
- The numerical lift check behind Fig. S17 (Section 3) is implemented in
  `verification/revision_followup/lifting_checks.py`. The figure illustrates the four-particle geometry.

See [verification/README.md](verification/README.md) for conventions and limitations.

## Low-temperature precision audit

[`verification/low_temperature/`](verification/low_temperature/README.md) provides
the low-temperature numerical audit: freshly constructed 50- and
80-decimal-digit kernels, temperature-resolved condition numbers, signed pair
forces, cancellation diagnostics, and local high-precision refinement. Saved
coordinates and benchmark results allow a direct fixed-coordinate reproduction;
separate commands repeat the original multistart searches. The lowest-temperature
largest force remains attractive after a 1.46% correction, while some weak bond
signs change during coordinate refinement. See that directory for the pinned
Python 3.12 numerical environment, execution commands, and scope limitations.
The follow-up checks add nine low-temperature points for N = 28, 36, 45,
the N = 55 self-stress comparison, and the analytic polynomial inverse limit
evaluated at four zero-temperature mode candidates. The smaller-shell repulsion
claim is restricted to the sampled finite-temperature range; the limit does not
support a universal threshold at N = 55.

## Supplementary calculations

The [calculation guide](calculations/README.md) gives the commands for reproducing
the shell comparisons at $N=15$ and $21$ (Note 3, Fig. S7), the comparison with
independent draws from the same one-body density and the [paired imaging test](calculations/comparison/paired.csv)
(Note 8, Fig. S21), and the exact
obtuse-triangle probability at $N=3$ with and without position noise (Note 10, Fig. S23).

[`verification/revision_followup/`](verification/revision_followup/README.md) contains
the $N=55$ mode comparison (Fig. S6), the dimensional-lifting checks (Fig. S17 and
additional $N=55$ diagnostics) and the original tests of position noise, temperature
misassignment and a missed atom (Table S3). The row for $\sigma=0.15a_0$
uses [16 noise realizations per gas shot](calculations/imaging/README.md).
The [paired comparison](calculations/comparison/paired.csv) in Fig. S21 also includes the independent controls.
The earlier $N=3$ importance-sampling calculation is retained for historical comparison.
The three raw robustness runs are available from the authors on request.
The repository supplies their SHA-256 checksums, generation scripts and summary results.

## Requirements

- Python 3.12 for the tested precision-audit environment (pinned dependencies in
  `verification/low_temperature/requirements.txt`). The legacy plotting scripts
  use the packages below.
- NumPy
- SciPy
- Matplotlib
- Figure 5 uses Matplotlib mathtext and PyMuPDF to check every plotted symbol.
- The legacy plotting scripts use `text.usetex=True` and require a working LaTeX
  installation with the cm-super fonts; `verification/low_temperature/` does
  not require TeX.

## Usage

```bash
# Main-text figures
python main_fig_N3_schematic.py
python main_fig_N6_combined.py
python melting_analysis.py 55
python phase_diagram.py

# Supplementary controls and figures
python melting_analysis.py 6
python sm_1body.py 6
python sm_1body.py 55
python sm_density.py 6
python sm_density.py 55
python sm_multiN.py
python sm_rmin_multiN.py
python sm_shell_radii_and_histogram.py
python sm_shell_radii_vs_temp.py
python sm_temperature.py
python sm_structural_transition.py

# Published Figs. 3, S9 and S16 from archived forces (run after sm_temperature.py)
python verification/low_temperature/plot_force_figures.py

# Current Supplementary Note 7 numerical comparisons
python verification/low_temperature/review_checks.py self-stress
python verification/revision_followup/lifting_checks.py
```

The figure commands above write to `figures/` at the repository root. The archived-force plotter accepts `--output DIR`.

## Units

All calculations use $\hbar=m=\omega=1$. Length is measured in $a_0=\sqrt{\hbar/(m\omega)}$, and the inverse-temperature parameter is $\varphi=\beta\hbar\omega$.
