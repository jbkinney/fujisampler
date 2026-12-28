Choosing a sampling method
==========================

Suppose we want every *lac* promoter in our library to have an activity
score between 5 and 7. We generated two libraries of 10,000 promoters
each. In one library, just **11** scored 6 or higher. In the other,
**5,034** did.

Both libraries satisfied our request. To decide which one we want, we
need to ask what should be equally likely.

.. _mean-or-interval:
.. _does-the-mean-matter-or-must-every-draw-qualify:

A mean and an interval
----------------------

In the :doc:`Quickstart </usage/quickstart>`, we asked for a mean score of 6.
Let's repeat that example using the same additive model and random seed.
You can :download:`download the Python script <choosing_a_method.py>`
to reproduce all three libraries and the figures on this page.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Use the Quickstart model and target.
   :end-before: # Give each eligible sequence equal probability.

The mean of the sampling distribution is 6. The mean of these 10,000
draws was 5.988. The array ``mean_library.phi`` contains the individual
activity scores, in Z units.

.. figure:: figures/lac-mean.png
   :width: 100%
   :alt: A histogram centered near 6, with 681 draws below 5 and 472 above 7.

   **Mean-constrained sampling.** The dashed line marks the target mean.
   The shaded interval from 5 to 7 is shown for comparison.

We got 1,153 scores outside the interval because we constrained only the
mean. If we want every draw to fall inside the interval, we need to
specify a **region**. For one trait, a region is a closed interval.

.. _what-should-be-uniform:

What should be uniform?
-----------------------

Consider four sequences of length two. Each X contributes 0 to the score
and each Y contributes 1. Suppose all four sequences are eligible.
The last two columns give the probability of drawing each sequence.

.. list-table::
   :header-rows: 1
   :class: method-comparison

   * - Sequence
     - Score
     - Uniform sequences
     - Uniform scores
   * - XX
     - 0
     - 1/4
     - 1/3
   * - XY
     - 1
     - 1/4
     - 1/6
   * - YX
     - 1
     - 1/4
     - 1/6
   * - YY
     - 2
     - 1/4
     - 1/3

**Uniform sequences.** Choose one of the four sequences at random.
There are two ways to get a score of 1, XY and YX. Together they
account for half the draws on average. Each of the other scores occurs
only a quarter of the time.

**Uniform scores.** Imagine choosing a score first, giving 0, 1 and 2
equal probability. If we choose 1, flip a fair coin to decide between
XY and YX. The probability of drawing XY is 1/3 × 1/2 = 1/6, as is the
probability of drawing YX. A sequence with score 0 or 2
is now twice as likely as either sequence with score 1.

Both distributions have mean 1. We could even get the same mean by
drawing only XY and YX. Of all distributions with this mean, drawing
uniformly from all four sequences gives the highest **sequence entropy**.

Two libraries in the same interval
----------------------------------

For the *lac* model, many more sequences score near 5 than near 7.
The number of sequences per unit of score is called the **genotypic
density**. The :doc:`lac promoter tutorial </usage/lac>` shows how
much this density varies across the full range of activity scores.

Region-constrained sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give every sequence whose score lies in [5, 7] the same probability.
This maximizes sequence entropy when the only requirement is that every
score lie in the interval. Since so many more sequences score near 5,
we expect most draws to come from that end of the interval.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Give each eligible sequence equal probability.
   :end-before: # Spread scores across the same interval.

Region-spanning sampling
~~~~~~~~~~~~~~~~~~~~~~~~

Now aim for roughly equal numbers of scores in equal parts of [5, 7].
To do this, FujiSampler has to give more probability to individual
sequences in parts of the interval where there are fewer to choose from.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Spread scores across the same interval.
   :end-before: # Check the number returned before summarizing the scores.

The adaptive grid placed six target means across the interval.
With ``relative_spacing=0.5``, each step is half the standard deviation
of the scores under mean-constrained sampling at the current target.
We choose the histogram bins independently of this
:meth:`target placement <fujisampler.Landscape.place_targets>`.

Check the returned draws
~~~~~~~~~~~~~~~~~~~~~~~~

We allowed 30 seconds for each region sampler to draw the library.
The sampler checks the time after each batch and can return fewer draws
than requested. Check the library size before interpreting the scores.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Check the number returned before summarizing the scores.
   :end-before: # Compare equal-width bins and the upper half.

.. list-table::
   :header-rows: 1
   :class: method-comparison

   * - Method
     - Draws
     - In [5, 7]
     - Mean
   * - Mean-constrained
     - 10,000
     - 8,847
     - 5.988
   * - Region-constrained
     - 10,000
     - 10,000
     - 5.170
   * - Region-spanning
     - 10,000
     - 10,000
     - 6.013

Every score in both region libraries fell inside [5, 7]. To see where
the scores fell, divide the interval into ten equal bins. The last five
bins contain all scores from 6 through 7.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Compare equal-width bins and the upper half.
   :end-before: # Plot the mean-constrained library on its full range.

.. figure:: figures/lac-region.png
   :name: region-comparison
   :width: 100%
   :alt: The upper half of the interval contains 11 region-constrained draws and 5,034 region-spanning draws.

   **Two libraries of 10,000 promoters in [5, 7].** Each bar
   counts draws in a bin 0.2 Z units wide. Both panels use the same axes.
   The shaded half of each panel covers scores from 6 to 7.

With **region-constrained sampling**, 6,820 draws fell in the first bin
alone, from 5 up to 5.2. Just 11 reached the upper half of the interval.
The last three bins were empty. An empty bin in a sample of this size
does not mean that no sequence can have a score there.

With **region-spanning sampling**, 5,034 draws reached the upper half.
A uniform score distribution would give an average of 1,000 draws per
bin. We observed 824 in the first bin, 984 in the last and as many as
1,084 in an interior bin. The coverage is approximate. Both the sampling
distribution and variation from one finite sample to the next affect
these counts.

.. _which-method-answers-my-question:

Choosing by objective
---------------------

Use mean-constrained sampling if you want a mean of 6 and can accept
scores outside [5, 7]. To study a typical promoter among those scoring
between 5 and 7, use region-constrained sampling. To compare promoters
across that activity range, region-spanning sampling gives you many more
examples at the high end.

.. list-table::
   :header-rows: 1
   :class: method-comparison

   * - Method
     - Specify
     - Traits
     - Check
   * - :meth:`Mean-constrained <fujisampler.Landscape.mean_constrained_sampler>`
     - ``target``
     - One or more
     - Sample mean of each trait
   * - :meth:`Region-constrained <fujisampler.Landscape.region_constrained_sampler>`
     - ``region``
     - One or two
     - Membership in the region
   * - :meth:`Region-spanning <fujisampler.Landscape.region_spanning_sampler>`
     - ``region`` and placement
     - One or two
     - Membership and coverage

For one trait, ``target`` is a number. For several traits, give one mean
per trait in model order. For two traits, a region is a polygon.
The :doc:`GB1 tutorial </usage/gb1>` shows how to specify a rectangle
and check both scores. A histogram of scores alone cannot
establish that individual sequences were equally likely.

.. _why-do-the-methods-differ:

How the methods work
--------------------

**Optional.** Mean-constrained sampling maximizes sequence entropy at
the requested mean. For a single trait, let φ(*s*) be the additive
score of a sequence *s*. Its probability has the form

   *p*\ :sub:`β`\ (*s*) ∝ exp[β φ(*s*)].

The **tilt** β controls how strongly the sampler favors higher or lower
scores. FujiSampler chooses β to give the requested mean. Because the
score is a sum, the exponential factors into a product. We can therefore
choose the symbol at each position independently.

For **region-constrained sampling**, FujiSampler first draws from a
tilted distribution. It discards draws outside the region and applies a
second filter inside the region to cancel the tilt. Simply discarding
the tails of the Quickstart library would leave the tilt in place.

For **region-spanning sampling**, FujiSampler mixes several tilted
distributions and chooses their weights to make the score distribution
approximately uniform. It keeps only draws in the region. Sequences
with the same score remain equally likely. This maximizes Shannon
entropy over sequences for the score distribution actually achieved.
As with the other methods, the same sequence can be drawn more than once.
