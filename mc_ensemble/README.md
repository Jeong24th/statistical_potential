# Thermal-ensemble Monte Carlo (Supplementary Note 8 and Methods)

The sampler draws configurations from the equilibrium density proportional to
$e^{-\beta_\varphi V_{\mathrm{total}}}$. The weight is positive for distinct particle
positions and vanishes when two particles coincide. We use single-particle
Metropolis moves with step sizes adapted only during burn-in, and replica
exchange with the temperature-dependent swap rule described in Methods.

## Files

- `mc_ensemble.py` — sampler (`run`), exact-N=2 validation (`validate`), pooled analysis
  with autocorrelation/ESS/split-R-hat diagnostics, Wilson intervals, and KDE modality
  tests (`analyze`).
- `make_si_figs.py` — plots the data for Fig. S19 (`fig_SM_mc_crossover.pdf`) and
  Fig. S20 (`fig_SM_mc_marginals.pdf`) from the run outputs, and prints the per-run crossover
  temperatures. In Fig. S20 the legend gives the reduced temperature
  $k_{\rm B}T/(\hbar\omega)$. The labels above the panels mark the guide lines for the
  G, I and P configurations. The numerical curves use the archived radii.
- `out/N55_run{A,B,C}.npz` — three independent N=55 replica-exchange runs (gas-like, crystalline and
  mixed initializations; 25 temperatures, 3x10^4 measurement sweeps, thinning 10).
- `out/N6_run{A,B}.npz` — N=6 comparison (random and crystalline initializations).
- `out/validate_val_T{0.5,1.0}.npz` — N=2 exact-distribution validation chains.
- `out/N55_summary.json`, `out/N6_summary.json` — per-temperature diagnostics and
  observables (acceptance, tau, ESS, R-hat, bond statistics, modality tests).

The N=55 archives store seven measurements per shot. The
[Fig. S21 audit](../calculations/s21_precision/README.md) reconstructed the
coordinates from the original seeds (A mixed 1001, B random 2002, C crystal 3003)
and reproduced all 1,575,000 archived values bit for bit. It verifies the
strongest-pair classification on these positions at extended precision.

## Reproduce

From this directory, run the validation and analyze the archived chains:

    python mc_ensemble.py validate --out out/validate.npz
    python mc_ensemble.py analyze --pattern "out/N55_run*.npz" --out out/N55
    python ../verification/revision_followup/mc_sampling_diagnostics.py --long-runs
    python make_si_figs.py

The command below replays the archived N=55 run A on the same 25-temperature
grid and writes the result to a separate file. The replay uses the same seed
and initialization as run A. Do not pool it with the archived runs as an
independent sample.

    python mc_ensemble.py run --N 55 --temps "0.40,0.44,0.48,0.52,0.55,0.58,0.60,0.62,0.64,0.67,0.70,0.75,0.80,0.90,1.00,1.15,1.30,1.40,1.45,1.50,1.55,1.60,1.70,1.85,2.00" --burn 5000 --sweeps 30000 --thin 10 --init mixed --seed 1001 --run-id N55-example --out out/example_N55.npz

For an independent run, choose a new `--seed` (the archived runs use 1001,
2002 and 3003) and a separate `--out` path. Changing `--run-id` alone only
changes the label.

For N=55, the pooled probability that the strongest canonical bond is
attractive crosses one half at $k_{\rm B}T_\times/(\hbar\omega)=0.661$
(95% block-bootstrap interval 0.653–0.671). The three long
runs give 0.6597, 0.6595 and 0.6660, with an rms spread of 0.003 about their mean.
The unperturbed pooled crossing of 0.639 in Table S3 comes from three separate
[robustness runs](../verification/revision_followup/README.md).
The [calculation guide](../calculations/README.md) covers the comparison with
independent draws from the same one-body density in Fig. S21.
For N=6 the probability stays below 0.07 at all sampled temperatures. The radial distributions vary little across the structural level crossings.

## Radial densities

Figure S20 uses the pooled radii of the innermost and third-closest particles.
The vertical guides mark the [archived minima](../verification/revision_followup/mode_vs_phi.json)
at $\varphi=0.5$ (G), $1$ (I) and $2$ (P). In panel (b) the corresponding
third radii in oscillator units are 0.783, 0.746 and 0.430.

In the [modality checks](out/N55_summary.json), local maxima must exceed 5% of
the highest density. Two maxima count as distinct if the density between them
falls at least 15% below the smaller one. For each temperature we tested the
pooled samples with Gaussian bandwidths of 0.8, 1 and 1.4 times
$1.06s n^{-1/5}$, where $s$ is the empirical standard deviation (divisor $n$).
The individual runs use the reference bandwidth. Neither radius showed a
resolved second peak under this criterion.
