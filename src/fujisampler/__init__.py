"""fujisampler: tilted sampling from additive trait landscapes.

A landscape is ``L`` independent **factors**, each with its own set of
**levels**. Exactly one level is chosen per factor, and each level carries a
``K``-vector of additive trait contributions. When every factor has the same
set of single-character levels, a choice of levels is an ordinary sequence
and the dense ``theta`` / ``thetas`` arguments describe the model directly.
Giving each factor its own levels covers a restricted alphabet at some
positions, and the assembly of scored parts such as promoter ``-35`` and
``-10`` elements, with the same mathematics.

The package exposes one sampler class per sampling method in the paper;
each class's constructor is the definition of that method.

Public API:

* :class:`MeanConstrainedSampler` -- mean-constrained sampling: objects
  that are maximally random given a specified mean trait value.
* :class:`RegionConstrainedSampler` -- region-constrained sampling:
  objects maximally random subject only to lying in a region (max-entropy
  over objects; trait values follow the density of states restricted to
  the region).
* :class:`RegionSpanningSampler` -- region-spanning sampling: a uniform
  trait density over a region or set of targets, optionally reshaped into
  any other density by a per-object ``acceptance_prob`` rejection filter.
* :class:`Landscape` -- define the model (``theta`` / ``thetas`` for a
  shared alphabet, ``factors`` for per-factor levels); score objects
  (``evaluate``); assemble a choice of levels into a string
  (``assemble``); analyze the saddle-point density of states and
  achievable region; place target points (``place_targets``); build
  samplers (``mean_constrained_sampler`` / ``region_constrained_sampler``
  / ``region_spanning_sampler``). Every sampler composes a ``Landscape``
  as ``sampler.landscape``.
* :class:`Library` -- the return type of ``sample``, with ``sequences``,
  ``phi``, ``levels`` and ``indices``.

Bundled example datasets (in :mod:`fujisampler.datasets`) provide empirical
landscapes: :func:`load_lac` (lac promoter) and :func:`load_gb1` (GB1).

Lower-level primitives (the CGF derivatives in ``_cgf``, the factor/level
model in ``_factors``, the multi-trait helpers in ``_multitrait``, the region
anchor solver in ``_region``, and the target-placement functions in ``_targets``)
remain importable from their submodules but are not part of the public API.
"""

from fujisampler.samplers import (
    MeanConstrainedSampler,
    RegionConstrainedSampler,
    RegionSpanningSampler,
)
from fujisampler.landscape import Landscape
from fujisampler._mixture import Library
from fujisampler.datasets import load_lac, load_gb1, gb1_p_bound

__all__ = [
    "MeanConstrainedSampler",
    "RegionConstrainedSampler",
    "RegionSpanningSampler",
    "Landscape",
    "Library",
    "load_lac",
    "load_gb1",
    "gb1_p_bound",
]
