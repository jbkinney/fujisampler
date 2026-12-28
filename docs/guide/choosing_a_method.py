"""Reproduce the lac comparison in Choosing a sampling method."""

# Use the Quickstart model and target.
import fujisampler
import numpy as np

landscape, wt = fujisampler.load_lac()
n = 10_000
region = (5.0, 7.0)

mean_sampler = landscape.mean_constrained_sampler(
    target=6.0
)
mean_library = mean_sampler.sample(n, seed=0)

# Give each eligible sequence equal probability.
constrained = landscape.region_constrained_sampler(
    region=region
)
constrained_library = constrained.sample(
    n, seed=0, time_budget_s=30
)

# Spread scores across the same interval.
spanning = landscape.region_spanning_sampler(
    region=region,
    method="adaptive_grid_1d",
    relative_spacing=0.5,
)
spanning_library = spanning.sample(
    n, seed=0, time_budget_s=30
)

# Check the number returned before summarizing the scores.
lo, hi = region
for library in (mean_library, constrained_library,
                spanning_library):
    scores = library.phi
    if len(scores) != n:
        raise RuntimeError("Incomplete library")
    inside = (lo <= scores) & (scores <= hi)
    print(len(scores), inside.sum(),
          f"{scores.mean():.3f}")

# Compare equal-width bins and the upper half.
edges = np.linspace(lo, hi, 11)
for library in (constrained_library, spanning_library):
    counts, _ = np.histogram(library.phi, bins=edges)
    print(counts)
    print("Draws at or above 6:", counts[5:].sum())

# Plot the mean-constrained library on its full range.
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def format_counts(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e3e6", linewidth=0.65)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Draws")


activity = "Additive activity (Z-score)"
fig_mean, ax = plt.subplots(figsize=(6.4, 2.65), layout="constrained")
format_counts(ax)
ax.axvspan(lo, hi, color="#d7ede8", zorder=0)
ax.hist(mean_library.phi, bins=np.linspace(3, 8, 51), color="#338d9d")
ax.axvline(6, color="#101c30", linestyle="--", linewidth=1.7)
ax.set(xlabel=activity, xlim=(3, 8), xticks=range(3, 9),
       ylim=(0, 700), yticks=[0, 200, 400, 600])
for x, tail, label in [(4.0, mean_library.phi < lo, "below 5"),
                       (7.52, mean_library.phi > hi, "above 7")]:
    ax.text(x, 450, f"{tail.sum():,}\n{label}", ha="center", color="#153743")

# Compare the two region libraries on identical axes.
fig_region, axes = plt.subplots(2, 1, figsize=(6.4, 4.85), layout="constrained")
panels = [
    ("Region-constrained", constrained_library, "#28768a"),
    ("Region-spanning", spanning_library, "#6957a3"),
]
for ax, (title, library, color) in zip(axes, panels):
    format_counts(ax)
    ax.axvspan(6, hi, color="#edf1f5", zorder=0)
    counts, _, bars = ax.hist(library.phi, bins=edges, color=color,
                              edgecolor="white", linewidth=0.9)
    ax.set(xlim=region, ylim=(0, 8000), yticks=[0, 2000, 4000, 6000],
           xticks=edges)
    ax.set_title(title, loc="left", weight="bold", fontsize=12, color=color)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in counts],
                 padding=3, fontsize=9, color="#172f44")
    upper = (library.phi >= 6).sum()
    ax.text(0.98, 0.80, f"{upper:,} draws at or above 6",
            transform=ax.transAxes, ha="right", color="#172f44", fontsize=11)
axes[-1].set_xlabel(activity)
plt.show()
