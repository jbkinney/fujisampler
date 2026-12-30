Specifying targets and regions
==============================

A target mean specifies the expected trait value over a distribution of
sequences. A region specifies which trait values an individual draw may
have. For example, a library can have a mean Hamming distance of 2.5
substitutions from wild type. A request for individual distances in
[2.4, 2.6] would exclude every sequence.

:download:`Download the Python script <targets_and_regions.py>` to reproduce
the examples and the GB1 plot. The plot requires Matplotlib.

.. _feasible-means:

Feasible target means
---------------------

For one trait, the smallest and largest attainable values are
``landscape.phi_min`` and ``landscape.phi_max``. A finite
:ref:`exponential tilt <tilting>` can place the mean anywhere strictly
between these limits.

Specify the target in the units returned by ``landscape.evaluate()``.
The *lac* model expresses predicted promoter activity as a Z-score
relative to uniformly random 75-base DNA sequences. A mean of 6 lies
within the accessible range.

.. literalinclude:: targets_and_regions.py
   :language: python
   :start-after: # A single mean
   :end-before: # End single mean

.. code-block:: text

   Activity limits = -6.70 to 9.31

Joint constraints
~~~~~~~~~~~~~~~~~

For two traits, the **accessible region** is the convex hull of the
trait pairs of all sequences. Its vertices are given by
``landscape.boundary()``. Choose a target inside this boundary and
list the means in the same order as the traits in the model.

The bundled GB1 model returns changes in binding energy first and
folding energy second, both in kcal/mol relative to wild type. We
can check whether a target is feasible with ``gb1.contains()``.

.. literalinclude:: targets_and_regions.py
   :language: python
   :start-after: # Joint means
   :end-before: # End joint means

.. code-block:: text

   (-15, 0) feasible as a mean = True
   (0, -15) feasible as a mean = True
   (-15, -15) feasible as a mean = False

.. figure:: figures/gb1-targets.png
   :alt: The mean pairs (−15, 0) and (0, −15) lie inside the accessible region. The lower left corner of the requested square, (−15, −15), lies outside it.

   The dashed line marks the boundary of the accessible region near
   wild-type GB1. The square is the sampling region used below.

We can lower either mean energy by 15 kcal/mol while keeping the
other at its wild-type value. Lowering both by that amount is
impossible under this model. The pair (−15, −15) falls outside the
accessible region.

For multiple traits, ``landscape.contains()`` tests whether the solver
can find a tilt that gives the requested means to numerical tolerance.
For a target close to the edge, compare its coordinates with the
polygon returned by ``gb1.boundary()``.

.. _specifying-regions:

Intervals and polygons
----------------------

Both region samplers accept a closed interval ``(lo, hi)`` with
``lo < hi`` for one trait or a polygon for two traits.
Use ``sampler.contains()`` to check whether
trait values fall within the specified region, including its boundary.

For example, we can restrict predicted *lac* activity to [5, 7].

.. literalinclude:: targets_and_regions.py
   :language: python
   :start-after: # Closed interval
   :end-before: # End closed interval

.. code-block:: text

   Proposal mean = 5.00
   Endpoints included = True

By default, the region-constrained sampler chooses the point in the
interval closest to the mean under uniform sequence sampling. Here that
mean is zero, so the **proposal mean** is 5. After
:ref:`removing the tilt <removing-the-tilt>`, the library in
:doc:`choosing-a-method` had a mean activity of 5.17.

For GB1, we specify the square in the figure by listing its vertices in
order around the boundary. Either direction works. The polygon may be
concave, but its edges must not cross.

.. literalinclude:: targets_and_regions.py
   :language: python
   :start-after: # Polygon
   :end-before: # End polygon

.. code-block:: text

   Lower left corner in polygon = True
   Proposal mean = [-5. -5.]

The lower left corner belongs to the requested polygon, yet no GB1
sequence can have that pair of energies. The sampler can draw only
from the part of the square that overlaps the accessible region.

For polygons, :meth:`~fujisampler.Landscape.optimal_target` chooses the
proposal mean that maximizes sequence entropy over the polygon's convex
hull. For a concave polygon, this mean can lie outside the polygon.
The sampler still checks each draw against the original boundary.

.. _target-placement:

Target placement
----------------

In region-spanning sampling, each target is the mean of one component
of a :ref:`mixture of tilted distributions <tilted-mixtures>`. For the
same *lac* interval, adaptive placement puts the means closer together
where the activity distributions are narrower.

.. literalinclude:: targets_and_regions.py
   :language: python
   :start-after: # Placement
   :end-before: # End placement

.. code-block:: text

   Target means = [5.34 5.68 6.   6.32 6.61 6.88]
   Mixture weights = [0.513 0.    0.145 0.    0.    0.342]

Only three of the six targets have positive weights. The first
component generates 51.3% of proposals on average. Its share of the
returned draws also depends on how often its proposals fall in [5, 7].
Activities can fall between targets or beyond the outermost targets
within this interval.

* With ``method="adaptive_grid_1d"``, ``relative_spacing=0.5`` sets the
  step to half the local standard deviation of the trait. For a regular
  grid, use ``method="grid"`` and give ``spacing`` in trait units.
* For a two-trait grid, ``phi_low`` and ``phi_high`` set the box over
  which the grid is constructed. Set them to the lower and upper
  bounds of a small polygon to avoid constructing a grid over the
  full range of both traits. The polygon filters the grid points.
* To supply your own component means, pass ``targets``. Include
  ``region`` as well if every draw must lie within a specified region.

The :doc:`GB1 tutorial </usage/gb1>` illustrates adaptive placement
in two dimensions. For stochastic placement, the seed passed to
the sampler constructor controls the target locations. The seed
passed to ``sample()`` controls the draws.

See :meth:`~fujisampler.Landscape.place_targets` for placement options
and :doc:`sampled-libraries` for checks on the returned library.
