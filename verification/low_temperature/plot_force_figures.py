"""Reproduce Fig. 3 and Supplementary Figs. S8 and S15 from the N=55 precision audit.

reference_forces.npz stores the signed 80-digit evaluations rounded for plotting.
The coordinates at phi = 2 and 3 are the locally refined configurations.
"""

import argparse
from itertools import groupby
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from scipy.linalg import cho_factor, cho_solve


DATA = Path(__file__).resolve().parent / "data"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "figures"
CASES = ("phi_0p5", "phi_1", "phi_2_refined", "phi_3_refined")
ATTRACTIVE = "#CC0000"
REPULSIVE = "#2255CC"


def draw_dominant_bonds(ax, positions, forces, marker_size):
    """Plot each particle's strongest pair once, including mutually selected pairs."""
    count = len(positions)
    i, j = np.triu_indices(count, 1)
    matrix = np.zeros((count, count))
    matrix[i, j] = matrix[j, i] = forces
    strongest = np.abs(matrix).argmax(axis=1)
    bonds = sorted({tuple(sorted((a, b))) for a, b in enumerate(strongest)})
    scale = np.max(np.abs(forces))
    attractive = 0
    for a, b in bonds:
        force = matrix[a, b]
        relative = abs(force) / scale
        attractive += int(force > 0)
        ax.plot(positions[[a, b], 0], positions[[a, b], 1],
                color=ATTRACTIVE if force > 0 else REPULSIVE,
                linewidth=0.5 + 2 * relative, alpha=0.5 + 0.4 * relative, zorder=3)
    ax.plot(*positions.T, "k*", ms=marker_size, zorder=6)
    limit = max(np.max(np.abs(positions)) * 1.2, 2)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel=r"$x/a_0$")
    return attractive, len(bonds) - attractive


def make_force_map(positions, forces, phi):
    """Fig. 3 top. Displace the innermost particle and evaluate the potential slice."""
    fixed = np.delete(positions, np.argmin(np.linalg.norm(positions, axis=1)), axis=0)
    beta_phi = np.sinh(phi)
    trap = 1 / np.cosh(phi / 2) ** 2
    fixed_d2 = np.sum((fixed[:, None] - fixed[None, :]) ** 2, axis=2)
    factor = cho_factor(np.exp(-fixed_d2 / (2 * beta_phi)), lower=True)
    logdet_fixed = 2 * np.log(np.diag(factor[0])).sum()
    axis = np.linspace(-6, 6, 120)
    x, y = np.meshgrid(axis, axis)
    grid = np.column_stack((x.ravel(), y.ravel()))
    distances2 = np.sum((grid[:, None] - fixed[None, :]) ** 2, axis=2)
    cross = np.exp(-distances2 / (2 * beta_phi))
    # The full determinant is det(K_fixed) times the scalar Schur complement.
    schur = 1 - np.sum(cross * cho_solve(factor, cross.T).T, axis=1)
    if not np.all(schur > 0):
        raise ValueError("Nonpositive Schur complement in the potential map.")
    potential = (0.5 * trap * (np.sum(fixed ** 2) + np.sum(grid ** 2, axis=1))
                 - (logdet_fixed + np.log(schur)) / beta_phi)
    potential = (potential - potential.min()).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    levels = np.linspace(0, np.percentile(potential, 88), 22)
    ax.contourf(x, y, potential, levels=levels, cmap="RdYlBu_r", extend="max", alpha=0.45)
    ax.contour(x, y, potential, levels=levels[::2], colors="k", linewidths=0.2, alpha=0.2)
    scale = np.max(np.abs(forces))
    for a, b, force in zip(*np.triu_indices(len(positions), 1), forces, strict=True):
        relative = np.sqrt(abs(force) / scale)
        ax.plot(positions[[a, b], 0], positions[[a, b], 1],
                color=ATTRACTIVE if force > 0 else REPULSIVE,
                linewidth=0.2 + 1.6 * relative, alpha=0.3 + 0.6 * relative)
    ax.plot(*positions.T, "k*", ms=3.5, zorder=6)
    ax.set(xlim=(-6, 6), ylim=(-6, 6), aspect="equal", xlabel=r"$x/a_0$", ylabel=r"$y/a_0$")
    ax.text(0.05, 0.95, r"$N=55$", transform=ax.transAxes, va="top")
    return fig


def make_distance_histogram(positions, forces):
    """Fig. S15. Count every unordered pair in 27 equal-width distance bins."""
    i, j = np.triu_indices(len(positions), 1)
    distances = np.linalg.norm(positions[i] - positions[j], axis=1)
    # Preserve the published 27 bins (in oscillator lengths) when binning
    # the refined coordinates. The upper edge is read from the vector figure.
    edges = np.linspace(0, 6.822284, 28)
    attractive = np.histogram(distances[forces > 0], bins=edges)[0]
    repulsive = np.histogram(distances[forces < 0], bins=edges)[0]
    total = attractive + repulsive
    valid = total > 0
    centers = (edges[1:] + edges[:-1]) / 2
    width = edges[1] - edges[0]

    fig, (counts, fractions) = plt.subplots(2, 1, figsize=(5.5, 5), sharex=True,
                                            gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.06})
    counts.bar(centers - 0.22 * width, attractive, 0.42 * width, color=ATTRACTIVE,
               edgecolor="#990000", linewidth=0.4, alpha=0.75, label="Attractive")
    counts.bar(centers + 0.22 * width, repulsive, 0.42 * width, color=REPULSIVE,
               edgecolor="#113399", linewidth=0.4, alpha=0.75, label="Repulsive")
    counts.set_ylabel("Number of pairs")
    counts.set_title(r"$N=55$, $\varphi=2$", fontsize=11)
    counts.legend(fontsize=9, framealpha=0.9)

    # In each populated interval shade the majority sign and show the exact fraction.
    signs = np.where(valid, np.where(attractive > repulsive, 1, -1), 0)
    for sign, indices in groupby(range(len(signs)), key=signs.__getitem__):
        run = list(indices)
        if sign:
            color = ATTRACTIVE if sign > 0 else REPULSIVE
            fractions.axvspan(edges[run[0]], edges[run[-1] + 1], color=color, alpha=0.06)
    colors = np.where(signs[valid] > 0, ATTRACTIVE, REPULSIVE)
    fractions.bar(centers[valid], attractive[valid] / total[valid], 0.85 * width,
                  color=colors, edgecolor=colors, alpha=0.6, linewidth=0.4)
    fractions.axhline(0.5, color="k", ls="--", lw=0.7, alpha=0.5)
    fractions.set(xlim=(0, 7), ylim=(0, 1.02), ylabel="Attractive fraction",
                  xlabel=r"Pair distance $/\, a_0$")
    fractions.set_yticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "", "0.5", "", "1"])
    fractions.xaxis.set_minor_locator(MultipleLocator(0.5))
    return fig


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    configurations = json.loads((DATA / "configurations.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42,
                         "text.usetex": False})
    with np.load(DATA / "reference_forces.npz", allow_pickle=False) as forces:
        fig, axes = plt.subplots(1, 4, figsize=(9, 2.5))
        fig.subplots_adjust(wspace=0.08, left=0.04, right=0.98, bottom=0.15, top=0.85)
        for ax, case in zip(axes, CASES, strict=True):
            phi = configurations[case]["beta"]
            positions = np.asarray(configurations[case]["positions"])
            attractive, repulsive = draw_dominant_bonds(ax, positions, forces[case], 3)
            ax.set_title(rf"$\varphi={phi:g}$", fontsize=10)
            ax.text(0.95, 0.05, f"{attractive}a/{repulsive}r", transform=ax.transAxes,
                    ha="right", fontsize=8)
            if ax is axes[0]:
                ax.set_ylabel(r"$y/a_0$")
            else:
                ax.tick_params(labelleft=False)
            print(f"Fig. S8, phi={phi:g}: {attractive} attractive, {repulsive} repulsive")
        fig.text(0.02, 0.98, r"$N=55$", va="top", fontsize=11)
        save(fig, output, "fig_SM_temp_N55_strongest")

        case = "phi_2_refined"
        positions = np.asarray(configurations[case]["positions"])
        signed = forces[case]
        fig, ax = plt.subplots(figsize=(5, 4.5))
        draw_dominant_bonds(ax, positions, signed, 4)
        ax.set(ylabel=r"$y/a_0$", title=r"$N=55,\quad\varphi=2$")
        save(fig, output, "fig_strongest_N55_beta2")
        save(make_force_map(positions, signed, configurations[case]["beta"]),
             output, "fig_N55_beta2")
        with plt.rc_context({"axes.linewidth": 0.8, "mathtext.fontset": "cm", "pdf.fonttype": 3}):
            save(make_distance_histogram(positions, signed), output, "fig_SM_distance_histogram")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for the four PDF panels (default: repository figures/).")
    main(parser.parse_args().output)
