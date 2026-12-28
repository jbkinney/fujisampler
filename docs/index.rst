FujiSampler
===========

FujiSampler is a Python package for generating diverse libraries of DNA, RNA,
or protein sequences. You specify the mean or range of a trait, such as
promoter activity. FujiSampler returns sequences paired with their scores.

You can use a built-in **additive model** or supply your own. The model scores
a sequence by adding up the contributions of the nucleotides or amino acids
at each position.

To try it, :doc:`install FujiSampler <installation>` and follow the
:doc:`Quickstart <usage/quickstart>`.

.. _sequence-diversity:

Why maximize sequence diversity?
--------------------------------

Suppose we want a library of 10,000 promoters with a mean activity score of 6.
We could include 5,000 copies of a promoter with a score of 5 and 5,000
copies of another with a score of 7. The mean would be exactly right,
but we would learn about only two sequences.

How much sequence diversity can we get while keeping the same mean?
Shannon entropy measures how uncertain we are about which sequence we
will draw next. Drawing from many equally likely sequences gives a higher
entropy than drawing from just two.

FujiSampler uses the **principle of maximum entropy**. Of all distributions
over sequences with the requested mean, the mean-constrained sampler
chooses the one with the highest Shannon entropy.

A first library
---------------

We can try this with the additive model of the *E. coli lac* promoter
included with FujiSampler. The model scores promoter activity in Z units
relative to uniformly random DNA. The array ``library.phi`` holds the
model scores in the same order as the sequences in ``library.sequences``.

.. code-block:: python

   import fujisampler

   landscape, wt = fujisampler.load_lac()
   sampler = landscape.mean_constrained_sampler(
       target=6.0
   )
   library = sampler.sample(10_000, seed=0)
   print(f"{library.phi.mean():.3f}")
   print(len(set(library.sequences)))

The mean score is **5.988**, close to our target of 6. All **10,000**
sequences in this sample are distinct. Each draw is independent, so
repeats are possible.

How much do the individual scores vary? The
:doc:`Quickstart <usage/quickstart>` shows the full distribution and how
to check the score of a sequence.

.. _which-sampling-method-should-i-use:

Three sampling methods
----------------------

* :class:`Mean-constrained sampling <fujisampler.MeanConstrainedSampler>`
  sets the **expected value** of each trait. Individual scores can fall
  above or below the target.
* :class:`Region-constrained sampling <fujisampler.RegionConstrainedSampler>`
  gives **equal probability to each sequence** with scores in the
  specified region. Some parts of the region may contain far more
  sequences than others.
* :class:`Region-spanning sampling <fujisampler.RegionSpanningSampler>`
  spreads **scores approximately evenly** across the region.

For one trait, a region is an interval. For two traits, it is a polygon.
In :doc:`guide/choosing-a-method`, we compare the three methods using
the same *lac* model.
The :doc:`lac promoter example <usage/lac>` illustrates a single trait.
The :doc:`GB1 example <usage/gb1>` shows how to sample two traits together.

.. _run-examples:

Run the examples
----------------

:download:`Download the Quickstart notebook <usage/quickstart.ipynb>`
or browse the `source code on GitHub <https://github.com/jbkinney/fujisampler>`_.
If you already have a fitted model, see
:class:`Landscape <fujisampler.Landscape>` in the :doc:`API Reference <api>`.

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

   guide/choosing-a-method

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Tutorials

   usage/lac
   usage/gb1

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Reference

   api
