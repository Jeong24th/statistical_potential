# Finite-temperature shell minima

Run `python shell_minima.py` from this folder. The script generates
`shell_minima.json` and `pair_minima.json` from scratch, with no input files.
The reference run used Python 3.12.10, NumPy 2.4.4, SciPy 1.17.1 and
mpmath 1.3.0. Numerical libraries can change the selected representative of a
degenerate minimum, its orientation, or the number of converged starts.

## Objective functions

Use oscillator units of length $a_0$ and energy $\hbar\omega$, and set
$\tau=k_{\rm B}T/(\hbar\omega)=1/\varphi$. All cases use

$$
U=\tfrac12 w^2\sum_i |x_i|^2-b^{-1}\log D,\qquad
K_{ij}=\exp[-|x_i-x_j|^2/(2b)].
$$

| JSON model | $b$ | $w$ | $D$ |
|---|---|---|---|
| `collective` | $\sinh\varphi$ | $1/\cosh(\varphi/2)$ | $\det K$ |
| `Eq8` | $\varphi$ | $1$ | $\prod_{i<j}(1-K_{ij}^2)$ |
| `matched_K` | $\sinh\varphi$ | $1/\cosh(\varphi/2)$ | $\prod_{i<j}(1-K_{ij}^2)$ |

The second row implements [Ciftja and Batle, Eq. (8)](https://arxiv.org/pdf/2109.03968#page=3).
The third holds the trap and kernel parameters fixed while changing the
determinant to a product of two-particle determinants. Compare the preferred
configurations across models and energy differences **within** a model at fixed temperature.

## Search and checks

For each $(N,\varphi)$, 300 starts per shell pattern have independent random
orientations for each ring, perturbed radial scales and Gaussian position
noise. Another 300 starts have independent positions uniform in a disk.
The same 1,200 initial point sets are used in each model at a given temperature.

| $N$ | Initial ring populations |
|---|---|
| 15 | 1+5+9, 1+4+10, 5+10 |
| 21 | 3+9+9, 3+7+11, 3+8+10 |

L-BFGS-B varies all Cartesian coordinates without shell constraints.
After optimization, consecutive sorted radii separated by more than
$0.25\,a_0$ define a shell boundary. The reported assignments persist for
every threshold from $0.20$ through $0.50\,a_0$.

Selected configurations are refined by Newton steps on the subspace
orthogonal to global rotation. The analytic Hessian is compared to
complex-step differentiation of the gradient. All selected configurations
have positive curvature on that subspace. Reevaluation at 60 decimal digits
gives a largest absolute gradient component below
$10^{-12}\,\hbar\omega/a_0$ for every reported minimum.
This procedure verifies local stability. A finite search cannot establish
global optimality. A hit has the same shell assignment, energy within
$10^{-8}\,\hbar\omega$ of the selected value and maximum absolute gradient
component below $10^{-5}\,\hbar\omega/a_0$. Hit frequencies measure optimizer
convergence and carry no thermal probability interpretation.

## Collective potential

| $N$ | $\tau$ | Occupation | $U$ | Hits | Smallest curvature excluding rotation | Largest gap within shells | Smallest gap between shells |
|---:|---:|---|---:|---:|---:|---:|---:|
| 15 | 1.5 | 1+5+9 | 24.37251934 | 901 | 0.356253 | 0.12908 | 0.74157 |
| 15 | 2.0 | 1+5+9 | 22.50451119 | 851 | 0.261572 | 0.17313 | 0.54474 |
| 21 | 0.5 | 3+9+9 | 33.73455197 | 354 | 0.209690 | 0.18977 | 0.78345 |
| 21 | 0.5 | 3+7+11 | 33.74948295 | 325 | 0.008842 | 0.10485 | 0.70637 |

For $N=21$, subtracting the 3+9+9 value from the lowest 3+7+11 value gives
$\Delta U=0.01493097959$. The ratio of the configurational probability
densities at the two minima is $\exp[-\sinh(2)\Delta U]=0.94729$.
Integrated probabilities of the two basins would require additional information.

## Pair-additive checks for 15 particles

| Model | $\tau$ | Lowest occupation | $U$ | Hits | $U_{1+5+9}-U_{5+10}$ |
|---|---:|---|---:|---:|---:|
| `Eq8` | 1.5 | 5+10 | 26.44995843 | 570 | 0.043281 |
| `Eq8` | 2.0 | 5+10 | 23.76130838 | 718 | 0.059676 |
| `matched_K` | 1.5 | 5+10 | 25.20137200 | 558 | 0.040195 |
| `matched_K` | 2.0 | 5+10 | 23.13489047 | 707 | 0.057223 |

[Ciftja and Batle, Fig. 4](https://arxiv.org/pdf/2109.03968#page=6)
reports 1+4+10 at both temperatures. We did not reproduce this assignment
in our unconstrained minimizations of their Eq. (8). The lowest solutions
have five inner particles and ten outer particles on alternating radii
separated by less than $0.163\,a_0$. The JSON files include all selected
coordinates and sorted radii for independent checks.
