Troubleshooting and FAQ
=======================

Installation and data
---------------------

Why does my notebook import the wrong version?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the :ref:`installation check <check-installation>` in the notebook.
Compare the Python executable and the location of the imported package
with the environment where you installed FujiSampler. If you changed
the installation while the notebook was running, restart the kernel.

Where are the example data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``fujisampler.load_lac()`` and ``fujisampler.load_gb1()`` use data bundled
with the package. Two tutorials use separate downloads.

* :doc:`usage/own-model` uses ``lac_model.zip``, which contains
  substitution effects, an intercept and reference predictions.
* :doc:`usage/deepstarr` uses ``deepstarr_v1.zip``, which contains the
  additive model and precomputed predictions.

Save the ZIP file linked at the top of the tutorial in the notebook's
working directory. Both notebooks read the compressed files directly.

Model predictions
-----------------

Why are all my predictions shifted by the same amount?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check the :ref:`intercept <model-intercept>`. If you kept it separate
from the coefficients, subtract it from your targets and add it back to
the returned trait values. If the coefficients already include the
intercept, adding it again shifts every prediction.

Why do the discrepancies vary among sequences?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare the row order with the sequence positions and the column order
with ``alphabet``. Check whether missing entries represent excluded
characters or zero contributions. For several traits, check the order
of the coefficient matrices. The
:ref:`worked example </usage/own-model.ipynb#check-the-imported-model>`
compares predictions for the same sequences before and after import.

Targets and regions
-------------------

I asked for a mean of 6. Why are some activities outside [5, 7]?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A mean constraint sets the expected activity. Individual draws can fall
outside the interval. To keep every activity within [5, 7], choose one
of the :ref:`two region samplers <comparison>`.

Why is my interval empty even though its midpoint is feasible?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check whether any sequence has a trait value in the interval.
For example, a mean Hamming distance of 2.5 is feasible, yet no sequence
has a distance in [2.4, 2.6]. The method ``landscape.contains()``
checks :ref:`target means <feasible-means>`.

If no sequence qualifies, ``sample()`` can run indefinitely with the
default settings. Set a :ref:`time limit <short-libraries>` with
``time_budget_s`` when testing a new region.

Why does a small polygon exceed the grid limit?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``method="grid"``, FujiSampler checks the number of grid points
before filtering by the polygon. Set ``phi_low`` and ``phi_high`` to
the minimum and maximum along each axis of your polygon. If the grid
is still too large, increase the :ref:`spacing <target-placement>`.

Sampled libraries
-----------------

Why did sampling stop before I received all the draws?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The warning identifies which limit was reached. Check
``sampler.last_accepted`` and ``sampler.last_proposed`` after the call.
If few proposals were accepted, verify the trait units and the region
before increasing the time limit or lowering ``min_efficiency``.
See :ref:`short-libraries`.

Should I remove repeated sequences?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep repeats when estimating the distribution you sampled. FujiSampler
draws with replacement, and removing repeats gives each distinct sequence
the same weight. If you need a list of unique sequences, keep the
:ref:`original draws <library-rows>` or record each sequence's count.

Why is the trait histogram uneven?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under region-constrained sampling, every eligible sequence is equally
likely. Trait values shared by many sequences occur more often. Use
region-spanning sampling for approximately uniform coverage of trait
space.

For a region-spanning library, first :ref:`check coverage <checking-coverage>`
using ``library.phi``. For two traits, inspect their joint distribution
as in the :doc:`GB1 tutorial <usage/gb1>`. Evaluating those same sequences
with a different model can give a different distribution, as in the
:ref:`DeepSTARR example </usage/deepstarr.ipynb#activity-coverage>`.
