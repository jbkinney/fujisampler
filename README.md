# FujiSampler

**Ultrafast design of maximally diverse sequences satisfying one or more additive constraints.**

`FujiSampler` generates sequences that have user-specified values for one or
more additive traits but which are otherwise maximally random. It identifies an
exponentially *tilted* sequence distribution centered on the desired trait
values using convex optimization — no iterative exploration of sequence space —
and then samples from it. The resulting libraries are provably drawn from a
maximum-entropy distribution: maximally diverse given the marginal distribution
of their trait values.

## Installation

FujiSampler requires Python 3.10 or later.

```bash
pip install fujisampler
```

## Quick example

```python
import fujisampler

# An empirical single-trait landscape (lac promoter activity) ships with the package.
landscape, wt = fujisampler.load_lac()

# Draw 10,000 sequences whose activity clusters around a target value.
library = landscape.mean_constrained_sampler(target=6.0).sample(10000, seed=0)

print(library.sequences[0])   # a designed sequence
print(library.phi.mean())     # mean trait value, near the target
```

FujiSampler implements three sampling methods, one class each:

- `MeanConstrainedSampler`: maximally random sequences with a specified mean
  trait value.
- `RegionConstrainedSampler`: maximally random sequences whose trait values lie
  in a specified region.
- `RegionSpanningSampler`: sequences whose trait values are spread
  approximately uniformly over a specified region.

Each sampler also has a factory method on `Landscape`, for example
`landscape.region_constrained_sampler(region=(4.0, 6.0))`. Mean-constrained
sampling supports any number of traits. Both region samplers accept a closed
interval for one trait or a simple polygon for two traits.

```python
landscape, _ = fujisampler.load_gb1()
box = [(-12, -12), (-2, -12), (-2, -2), (-12, -2)]
sampler = landscape.region_constrained_sampler(region=box)
library = sampler.sample(1000, seed=0)
assert sampler.contains(library.phi).all()
```

List polygon vertices in either direction around the boundary. The polygon
may be concave. Both samplers include the boundary. For region-constrained
sampling, `landscape.optimal_target(region)` maximizes sequence entropy over
the convex hull. The sampler tests membership in the original polygon.

## Documentation

The [Quickstart](docs/usage/quickstart.ipynb) shows how to draw a first library.
[Choosing a sampling method](docs/guide/choosing-a-method.rst) compares all three samplers.
The [lac promoter](docs/usage/lac.ipynb) and [GB1](docs/usage/gb1.ipynb)
tutorials use the bundled data.

Install the optional dependencies to run the tutorials.

```bash
pip install "fujisampler[notebooks]"
```

To build the documentation locally, install uv and Pandoc. From the
repository root, run `./docs/build_docs.sh` and open `docs/html/index.html`.
Sphinx uses the saved notebook outputs.

## Citation

Justin B. Kinney (2026). FujiSampler: ultrafast design of maximally diverse
sequences satisfying one or more additive constraints.
