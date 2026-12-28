.. _api:

API Reference
=============

Samplers
--------

.. autoclass:: fujisampler.MeanConstrainedSampler
    :members: sample

.. autoclass:: fujisampler.RegionConstrainedSampler
    :members: sample, contains

.. autoclass:: fujisampler.RegionSpanningSampler
    :members: sample, contains

Landscape
---------

.. autoclass:: fujisampler.Landscape
    :members: mean_constrained_sampler, region_constrained_sampler, region_spanning_sampler, evaluate, density, log_density, beta, sigma, covariance, mean, optimal_target, contains, boundary, place_targets

Library
-------

.. autoclass:: fujisampler.Library
    :members:

Example data
------------

.. autofunction:: fujisampler.load_lac

.. autofunction:: fujisampler.load_gb1

.. autofunction:: fujisampler.gb1_p_bound
