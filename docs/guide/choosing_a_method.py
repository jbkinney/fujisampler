"""Reproduce the lac libraries and figures in Choosing a sampling method.

Run with the notebook dependencies. Figures are written to ./figures/.
"""

from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid

# Mean-constrained library
import fujisampler

landscape, wt = fujisampler.load_lac()
sampler = landscape.mean_constrained_sampler(target=6.0)
activity = sampler.sample(10_000, seed=0).phi
print(f"Mean activity = {activity.mean():.3f}")

# Filter diagnostic
region = (5.0, 7.0)
lo, hi = region
filtered = activity[(lo <= activity) & (activity <= hi)]
print(f"Draws retained by filtering = {len(filtered):,}")

# Region-constrained library
constrained = landscape.region_constrained_sampler(region=region)
uniform = constrained.sample(10_000, seed=0).phi
print(f"Proposal mean = {constrained.target:.2f}")
print(f"Mean activity = {uniform.mean():.3f}")

# Region-spanning library
spanning = landscape.region_spanning_sampler(
    region=region, method="adaptive_grid_1d", relative_spacing=0.5
)
spread = spanning.sample(10_000, seed=0).phi
print(f"Targets placed = {len(spanning.targets)}")
print(f"Positive weights = {(spanning.weights > 0).sum()}")

# Check the libraries
assert len(activity) == len(uniform) == len(spread) == 10_000
assert constrained.contains(uniform).all() and spanning.contains(spread).all()
for label, data in [("Filtered", filtered), ("Constrained", uniform), ("Spanning", spread)]:
    print(f"{label}: {(data >= 6).sum():,} of {len(data):,} draws with activity at least 6")


def save(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def normalize(y, x):
    return y / trapezoid(y, x)


def tilted_density(x, log_rho, beta):
    """Approximate the activity density from the saddle-point genotypic density."""
    log_p = log_rho + beta * x
    return normalize(np.exp(log_p - log_p.max()), x)


if __name__ == "__main__":
    teal, blue, purple = "#21847b", "#457ab7", "#7755a3"
    ink, shade = "#152b41", "#e2efee"
    xlabel = "Promoter activity (Z-score)"
    fig, ax = plt.subplots(figsize=(7, 2.55), layout="constrained")
    ax.axvspan(lo, hi, color=shade, label="Interval [5, 7]")
    ax.hist(activity, bins=np.linspace(2, 9, 71), density=True, color=teal)
    ax.axvline(6, color=ink, ls=":", lw=1.8, label="Target mean")
    ax.set(xlabel=xlabel, ylabel="Probability density")
    ax.legend(frameon=False)
    save(fig, "lac-mean")

    # Use the same proposal for all three steps. Each panel has unit area.
    grid = np.linspace(-6.65, 9.25, 1591)
    log_rho = landscape.log_density(grid)
    proposal = tilted_density(grid, log_rho, constrained.beta)
    inside = (grid >= lo) & (grid <= hi)
    x = grid[inside]
    restricted = normalize(proposal[inside], x)
    corrected = normalize(restricted * np.exp(-constrained.beta * (x - lo)), x)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.75), layout="constrained")
    for ax, u, y, title in zip(
        axes, [grid, x, x], [proposal, restricted, corrected],
        ["Tilted proposal", "Restrict to [5, 7]", "Remove the tilt"]
    ):
        ax.axvspan(lo, hi, color=shade)
        ax.fill_between(u, y, color=blue, alpha=.7)
        ax.plot(u, y, color=ink, lw=1.2)
        ax.set(xlim=(2, 8), xticks=[2, 4, 5, 6, 7, 8], ylim=(0, y.max() * 1.12))
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("Probability density")
    fig.supxlabel(xlabel, fontsize=10)
    save(fig, "lac-correction")

    # Compare the same three components before restricting to the interval.
    active = spanning.weights > 0
    targets = spanning.targets[active]
    weights = spanning.weights[active]
    components = np.array([tilted_density(grid, log_rho, landscape.beta(t)) for t in targets])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.15), sharey=True, layout="constrained")
    equal = np.full_like(weights, 1 / len(weights))
    for ax, q, title in zip(axes, [equal, weights], ["Equal weights", "Fitted weights"]):
        ax.axvspan(lo, hi, color=shade)
        for p, w, color in zip(components, q, cycle([blue, "#b84b20", purple])):
            ax.plot(grid, w * p, lw=1.7, color=color, label=f"{w:.3f}")
        ax.plot(grid, q @ components, lw=2, color=ink, label="Sum")
        ax.set(xlim=(3, 8.5), ylim=(0, .54))
        ax.set_title(title, fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper left", handlelength=1.2)
    axes[0].set_ylabel("Probability density")
    fig.supxlabel(xlabel, fontsize=10)
    save(fig, "lac-mixture")

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), layout="constrained")
    for ax, values, means, title, color in zip(
        axes, [filtered, uniform, spread], [[6], [constrained.target], targets],
        ["Filter only", "Region-constrained", "Region-spanning"], [teal, blue, purple]
    ):
        ax.hist(values, bins=np.linspace(lo, hi, 41), density=True, color=color)
        for target in means:
            ax.axvline(target, ls=":", lw=1.6, color=ink)
        ax.set(xlim=(4.94, 7.06), xticks=[5, 6, 7])
        ax.set_title(title, fontsize=11)
    for ax in axes[::2]:
        ax.set_ylim(0, .85)
    axes[0].set_ylabel("Probability density")
    fig.supxlabel(xlabel, fontsize=10)
    save(fig, "lac-region")
