"""Reproduce the examples and the GB1 plot in Specifying targets and regions."""

# A single mean
import fujisampler

lac, _ = fujisampler.load_lac()
print(f"Activity limits = {lac.phi_min:.2f} to {lac.phi_max:.2f}")
assert lac.contains(6.0)
mean_sampler = lac.mean_constrained_sampler(target=6.0)
# End single mean

# Joint means
gb1, _ = fujisampler.load_gb1()
for pair in [(-15, 0), (0, -15), (-15, -15)]:
    print(f"{pair} feasible as a mean = {gb1.contains(pair)}")
# End joint means

# Closed interval
interval = (5.0, 7.0)
constrained = lac.region_constrained_sampler(region=interval)
print(f"Proposal mean = {constrained.target:.2f}")
print("Endpoints included =", constrained.contains(interval).all())
# End closed interval

# Polygon
box = [(-15, -15), (-5, -15), (-5, -5), (-15, -5)]
protein = gb1.region_constrained_sampler(region=box)
print("Lower left corner in polygon =", protein.contains((-15, -15)))
print("Proposal mean =", protein.target.round(2))
# End polygon

# Placement
spanning = lac.region_spanning_sampler(
    region=interval, method="adaptive_grid_1d", relative_spacing=0.5
)
print("Target means =", spanning.targets.round(2))
print("Mixture weights =", spanning.weights.round(3))
# End placement


def plot_gb1(landscape, region):
    """Show the part of the accessible boundary near the requested polygon."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.set(xlim=(-21, 6), ylim=(-21, 6), aspect="equal",
           xticks=range(-20, 6, 5), yticks=range(-20, 6, 5),
           xlabel="Change in binding energy (kcal/mol)",
           ylabel="Change in folding energy (kcal/mol)")
    ax.add_patch(Polygon(landscape.boundary(), facecolor="#e2efee",
                         edgecolor="#bb3947", lw=1.45, ls="--",
                         label="Accessible region"))
    ax.add_patch(Polygon(region, facecolor="none", edgecolor="#172e44",
                         lw=1.25, label="Requested region"))
    ax.plot([-15, 0], [0, -15], "o", ms=7, color="#15796e", label="Feasible mean")
    ax.plot(-15, -15, "X", ms=8, color="#bb3947", label="Infeasible mean")
    ax.plot(0, 0, "*", color="#f1c04c", mec="#172e44", ms=13, label="Wild type")
    for x, y in [(-15, 0), (0, -15), (-15, -15)]:
        label = f"({x}, {y})".replace("-", "−")
        ax.annotate(label, (x, y), xytext=(0, 9 if y == 0 else -17),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False,
              labelspacing=1.1)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/gb1-targets.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_gb1(gb1, box)
