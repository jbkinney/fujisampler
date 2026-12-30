FujiSampler
===========

.. _sequence-diversity:
.. _why-maximize-sequence-diversity:

FujiSampler is a Python package for generating libraries of DNA, RNA, or
protein sequences that satisfy constraints on one or more additive traits
but are otherwise maximally random.

Given a target mean, FujiSampler uses convex optimization to find the
**maximum-entropy distribution** over sequences with that mean. Because
the trait is additive, this distribution factorizes across positions.
We can therefore draw sequences independently without an iterative
search through sequence space.

.. _run-examples:
.. _run-the-examples:

Installation
------------

.. code-block:: console

   $ python -m pip install fujisampler

See :doc:`installation` for the Jupyter and plotting dependencies used
in the tutorials.

A first library
---------------

For the wild-type *E. coli lac* promoter, the bundled additive model
predicts an activity 5.05 standard deviations above the mean for uniformly
random DNA. We use this model to generate 10,000 DNA sequences with a
target mean activity of 6.

.. code-block:: python

   import fujisampler

   landscape, wt = fujisampler.load_lac()
   sampler = landscape.mean_constrained_sampler(target=6.0)
   library = sampler.sample(10_000, seed=0)
   print(f"Mean activity = {library.phi.mean():.3f}")

.. code-block:: text

   Mean activity = 5.988

The :doc:`Quickstart <usage/quickstart>` compares this library with
uniformly random DNA and shows how to save the sequences and their
predicted activities.

FujiSampler can also constrain multiple traits simultaneously. In the
:doc:`GB1 tutorial <usage/gb1>`, we jointly constrain binding and folding
energies to generate libraries of variants with different predicted
fractions of protein bound to IgG.

.. _which-sampling-method-should-i-use:

Three sampling methods
----------------------

* **Mean-constrained sampling** draws sequences from the maximum-entropy
  distribution with a specified mean for each trait.
* **Region-constrained sampling** draws uniformly from all *sequences*
  whose trait values lie within a specified region.
* **Region-spanning sampling** draws sequences whose *trait values* are
  spread approximately uniformly across a specified region.

In version 0.1.0, mean constraints support one or more traits. The two
region methods support an interval for one trait or a polygon for two.

Key concepts
------------

.. list-table::
   :class: method-comparison
   :widths: 37 63

   * - :doc:`Additive landscapes <guide/additive-landscapes>`
     - Calculate trait values from a table of coefficients.
   * - :ref:`Maximum entropy <maximum-entropy>`
     - See how FujiSampler maximizes sequence diversity for a given mean trait value.
   * - :ref:`Exponential tilting <tilting-example>`
     - See how the target mean changes the distributions of sequences and trait values.
   * - :ref:`Genotypic density </usage/lac.ipynb#genotypic-density>`
     - Estimate how many sequences lie near a given point in trait space.
   * - :ref:`Uniform sampling in sequence space and trait space <comparison>`
     - Compare the three methods on the same promoter model.
   * - :ref:`Feasible target means <feasible-means>`
     - Check whether several trait means can be achieved together.
   * - :ref:`Sampling efficiency <library-counts>`
     - Distinguish proposed, accepted and returned draws.

Contents
--------

* **Getting Started** · :doc:`installation` · :doc:`usage/quickstart`
* **User Guide** · :doc:`guide/additive-landscapes` · :doc:`guide/choosing-a-method` ·
  :doc:`guide/targets-and-regions` · :doc:`guide/sampled-libraries`
* **Tutorials** · :doc:`usage/lac` · :doc:`usage/gb1` ·
  :doc:`usage/own-model` · :doc:`usage/deepstarr`
* **Reference** · :doc:`api` · `Source on GitHub <https://github.com/jbkinney/fujisampler>`_
* **Help** · :doc:`troubleshooting`

.. toctree::
   :hidden:
   :maxdepth: 1

   Home <self>

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Getting Started

   installation
   usage/quickstart

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: User Guide

   guide/additive-landscapes
   guide/choosing-a-method
   guide/targets-and-regions
   guide/sampled-libraries

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Tutorials

   usage/lac
   usage/gb1
   usage/own-model
   usage/deepstarr

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Reference

   api

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Help

   troubleshooting
