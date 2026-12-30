.. _api:

API Reference
=============

Start with the object you want to create or inspect.

.. list-table::
   :class: api-links
   :widths: auto

   * - :ref:`landscape`
     - Specify a model and calculate trait values.
   * - :ref:`sampler-reference`
     - Choose a distribution and draw a library.
   * - :ref:`library-reference`
     - Access sampled sequences and their trait values.
   * - :ref:`example-data`
     - Load the bundled *lac* and GB1 models.

.. _landscape:

Landscapes
----------

:doc:`guide/additive-landscapes` shows how to construct a landscape from
a table of coefficients. The :doc:`Quickstart <usage/quickstart>` shows
how to predict promoter activity with the bundled *lac* model.

.. autoclass:: fujisampler.Landscape
    :members: levels, names, assemble, evaluate, contains, boundary, mean, density, log_density, beta, sigma, covariance, optimal_target, place_targets, mean_constrained_sampler, region_constrained_sampler, region_spanning_sampler

.. _sampler-reference:

Samplers
--------

See :doc:`guide/choosing-a-method` for the objectives of the three samplers.
Each class has a corresponding method on :class:`~fujisampler.Landscape`.

.. _drawing-and-stopping:

Drawing and stopping
~~~~~~~~~~~~~~~~~~~~

Each sampler provides a ``sample`` method. The counts ``last_proposed``
and ``last_accepted`` include the entire final batch. Check
``len(library.sequences)`` for the number of draws returned.

Placement and weighting
~~~~~~~~~~~~~~~~~~~~~~~

See :meth:`~fujisampler.Landscape.place_targets` for the placement options
used in region-spanning sampling.

Sampler classes
~~~~~~~~~~~~~~~

.. autoclass:: fujisampler.MeanConstrainedSampler
    :members: sample

.. autoclass:: fujisampler.RegionConstrainedSampler
    :members: sample, contains

.. note::

   The exact reshaping described below assumes a uniform starting
   distribution of trait values. In practice, region-spanning sampling is
   approximately uniform. The final distribution is proportional to the
   starting distribution times ``acceptance_prob``. For example, accepting
   every draw with probability 0.5 leaves any unevenness unchanged.

.. autoclass:: fujisampler.RegionSpanningSampler
    :members: sample, contains

.. _library-reference:

Library
-------

Each entry in ``library.phi`` gives the trait values of the corresponding
sequence in ``library.sequences``. Repeated draws retain their own entries.

.. autoclass:: fujisampler.Library
    :members:

.. _example-data:

Example data
------------

The tutorials :doc:`usage/lac` and :doc:`usage/gb1` use the following models.

.. autofunction:: fujisampler.load_lac

.. autofunction:: fujisampler.load_gb1

The GB1 model returns energy **changes** relative to wild type.
The function below takes **absolute** binding and folding energies.
Add the corresponding wild-type energies before calling it.

.. autofunction:: fujisampler.gb1_p_bound
