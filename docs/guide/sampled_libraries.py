"""Check a region-spanning lac library and write lac_draws.csv."""

# Sample
import fujisampler

lac, _ = fujisampler.load_lac()
sampler = lac.region_spanning_sampler(
    region=(5, 7), method="adaptive_grid_1d", relative_spacing=0.5
)
n = 10_000
library = sampler.sample(n, seed=0, min_efficiency=0.01)
print(f"Draws returned = {len(library.sequences):,}")
assert len(library.sequences) == n
# End sample

# Proposal counts
print(f"Proposed = {sampler.last_proposed:,}")
print(f"Accepted = {sampler.last_accepted:,}")
print(f"Sampling efficiency = {sampler.last_efficiency:.2%}")
# End proposal counts

# Paired values
import numpy as np

activity = library.phi
predicted = lac.evaluate(seqs=library.sequences)
np.testing.assert_allclose(activity, predicted)
print(f"Activity of the first draw = {activity[0]:.3f}")
# End paired values

# Check coverage
assert sampler.contains(activity).all()
counts, edges = np.histogram(activity, bins=4, range=(5, 7))
for lo, hi, count in zip(edges[:-1], edges[1:], counts):
    print(f"{lo:.1f}–{hi:.1f}   {count:,} draws")
# End check coverage

# Repeats
distinct = len(set(library.sequences))
print(f"Distinct sequences = {distinct:,}")
# End repeats

# Export
import pandas as pd

draws = pd.DataFrame({
    "sequence": library.sequences,
    "activity_z": activity,
})
draws.to_csv("lac_draws.csv", index_label="draw_id")
# End export
