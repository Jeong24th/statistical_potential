# Independent positions with the canonical one-body density

This directory reproduces the $N=55$ control. Each temperature has 20,000 independent shots of 55 particles. The control preserves the one-body density of the ideal trapped Fermi gas at fixed particle number. Conditional on the temperature, the particles in a control shot are independent. The analysis temperature equals the sampling temperature. A second classification applies independent Gaussian errors of standard deviation $0.15a_0$ to each coordinate of the same shots.

## Reproduction

Run these commands from this directory. No input files from earlier calculations are required. The reference environment used Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1 and mpmath 1.3.0.

```text
python -B control.py --workers 3
python -B refine.py --workers 3
python -B validate.py
python -B audit.py
```

The first step writes two intermediate CSV files ending in `_raw.csv` and small arrays named `check_*.npz`. The second step uses those files to replace the flagged classifications in the final counts. On different systems a change of LAPACK implementation can alter the set of flagged shots. The final probabilities are in `control.csv` and `control_noise.csv`. The diagnostics are in `validation.json` and `audit.json`.

The `T` column gives $\tau=k_{\rm B}T/(\hbar\omega)$. Lengths are in units of $a_0$. The column `attractive` counts shots with an attractive strongest canonical pair force and `P_att` divides this count by `shots`. In both files the radial moments and integration diagnostics describe the underlying positions before adding noise. The `delta` column gives the net correction to the attractive count in the high-precision pass. The `changed` and `changed_indices` fields give the total number of changed classifications and their zero-based shot indices.

## Sampling the marginal

Write $s_i=n_x+n_y$ for orbital $i$ and $w_i=\exp[(9.5-s_i)/\tau]$. The common energy shift cancels at fixed $N$ and keeps the coefficients in range. With $E_k=[z^k]\prod_i(1+zw_i)$ and $E_k^{(-i)}$ defined by omitting orbital $i$, its occupation is

$$
f_i=\frac{w_i E_{N-1}^{(-i)}}{E_N}.
$$

All orbitals within a shell have the same occupation. Forward and backward coefficient recurrences use only nonnegative terms. We include all shells through $s=100$. The probability that any omitted orbital is occupied is bounded by

$$
\frac{E_{N-1}}{E_N}\sum_{s>100}(s+1)\exp[(9.5-s)/\tau],
$$

where the ratio is evaluated on the retained states. Indeed, the expected number in the tail bounds this probability. The full-space occupation of each omitted orbital is at most its weight times the full ratio. The ratio cannot increase as orbitals are added, since the elementary symmetric coefficients satisfy $E_{N-1}^2\ge E_{N-2}E_N$. This bound stays below $2.53\times10^{-18}$ at all 25 temperatures.

The normalized one-particle density is $p_\tau(x,y)=N^{-1}\sum_i f_i|\psi_{n_x}(x)\psi_{n_y}(y)|^2$ with normalized oscillator functions. Evaluating at $(r,0)$ exploits rotational invariance. Cumulative Simpson quadrature of $2\pi r p_\tau(r,0)$ on $0\le r\le20$ with spacing 0.0002 gives the radial distribution. We invert its piecewise linear interpolation and draw a uniform angle. The stream for temperature index $j=0,\ldots,24$ uses PCG64 with NumPy SeedSequence entropy `[10550023, j]`. The noise stream uses `[10550023, j, 1]`.

Increasing the shell cutoff to 120, extending the grid to 22 and halving its spacing changes the interpolated radial CDF by less than $1.54\times10^{-9}$ at the grid points. The original normalization error is below $3.3\times10^{-14}$. The integrated mean squared radius agrees with $N^{-1}\sum_i(s_i+1)f_i$ to within $6.2\times10^{-13}$. The empirical mean at each temperature is within 2.15 standard errors of that expectation.

## Classifier and numerical checks

The same canonical classifier is used for all positions. For $i<j$, form $q_{ij}=r_{ij} K_{ij}(K^{-1})_{ij}$ with $K_{ij}=\exp[-r_{ij}^2/(2\sinh(1/\tau))]$. Let $A=\max q_{ij}$ and $R=-\min q_{ij}$. The strongest pair is attractive if $A>R$. The relative gap is $(A-R)/\max(A,R)$.

For each temperature and noise condition we reclassify the following shots using a Cholesky factorization with 210 fractional bits, including high-precision construction of the kernel from the sampled coordinates.

- The estimated condition number $\kappa_1=\|K\|_1\|K^{-1}\|_1$ exceeds $10^{15}$.
- The absolute relative gap falls below $10^{-16}\kappa_1$.
- The shot has the highest estimated condition number or the smallest absolute relative gap.

The extended-precision calculation changed 7 of 1,968 screened clean shots and 10 of 1,899 screened noisy shots. The largest net probability change at any one temperature was 0.00005. A separate 70-digit matrix inversion checked the most ill-conditioned and closest screened cases at the three lowest temperatures for each noise condition. All 12 checks agreed to double precision on the relative gap.

An additional double-precision Cholesky calculation on all 120,000 classifications at the three lowest temperatures disagreed with the initial inversion or failed to factorize the matrix in 18 cases. All 18 were already covered by the high-precision screen.

The [full Fig. S21 precision audit](../s21_precision/README.md) extends the earlier screening to all 500,000 controls before and after adding noise. The same 17 sign changes were found. Outside the original screen one pair changed before noise and one after noise, both with unchanged signs. All four paired counts at each temperature agree with the original analysis. The [affected controls](../s21_precision/controls_changes.csv) include both pair and sign comparisons.

The control probability fluctuates around one half at low temperatures. The crossings listed in `validation.json` are all sign changes from linear interpolation of the sampled points. They do not identify a unique crossover temperature.
