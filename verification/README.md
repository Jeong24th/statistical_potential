# Verification of the canonical pair decomposition

## Supplementary Note 7

The five sections cover (1) the definition and sign convention, (2) self-stresses
and the count of free parameters, (3) characterization by continuation across
dimension, (4) the minimum-norm comparison and cluster separability, and
(5) the collinear limit and one-dimensional log-gas.
The planar freedom is described by self-stress. The dimension count appears after main-text Eq. (5) and in Eq. (S6).

The canonical prescription is singled out among continuous, distance-based
assignments that reproduce the same determinant-potential force in every
dimension up to N - 1. Continuity and distance dependence within the plane alone
do not give uniqueness. For N = 3, the central decomposition is unique on
non-collinear configurations; collinear values require the continuation condition.

The retained numerical comparisons are:

| Current result | Reproduction |
|---|---|
| N = 55 canonical/minimum-norm comparison, Table S2 in Section 4 | `low_temperature/review_checks.py self-stress` |
| Numerical check of the N = 4 lift in Fig. S16, Section 3 | `revision_followup/lifting_checks.py` |

Figure S17 shows how the minimum-norm decomposition can violate cluster separability. At infinite separation, two collinear dimers retain two inter-dimer pair forces of magnitude $u/2$, where $u$ is the repulsive force within an isolated dimer.

For $N\geq3$ and $D\geq2$ at finite positive temperature, every cluster-separable central decomposition has an attractive pair for some configurations. An isolated obtuse triangle has a unique decomposition. For planar systems with $N\geq4$, individual bond signs can depend on the decomposition.

For current precision protocols, reference data and commands, see
[low_temperature/README.md](low_temperature/README.md) and
[revision_followup/README.md](revision_followup/README.md).

## Figure 5

The [Figure 5 verification](figure5/README.md) supplies the complete 702-point plotting table and the search, precision and vector-mark checks.
