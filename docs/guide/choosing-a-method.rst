Choosing a sampling method
==========================

The *lac* model predicts promoter activity for any 75-base DNA sequence.
Activities are expressed as Z-scores relative to uniformly random sequences.
We use this model to generate three types of libraries. The
**mean-constrained library** has a target mean activity of 6. The other
two libraries contain only sequences with activities between 5 and 7.
For the **region-constrained library**, we draw uniformly from all
eligible sequences. In the **region-spanning library**, activities are
distributed approximately uniformly across the interval.

:download:`Download the Python script <choosing_a_method.py>` to reproduce
the libraries and plots.

.. _does-the-mean-matter-or-must-every-draw-qualify:
.. _mean-or-interval:
.. _why-do-the-methods-differ:
.. _a-mean-and-an-interval:
.. _how-the-methods-work:

Mean-constrained sampling
-------------------------

We start with the library from the :doc:`Quickstart </usage/quickstart>`.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Mean-constrained library
   :end-before: # Filter diagnostic

.. code-block:: text

   Mean activity = 5.988

.. figure:: figures/lac-mean.png
   :alt: Promoter activities center on 6 and extend beyond both ends of the interval from 5 to 7.

   The dotted line marks the target mean. Some of the 10,000 draws fall
   outside the shaded interval [5, 7].

.. _tilting:
.. _exponential-tilting:
.. _maximum-entropy:

Maximum entropy and exponential tilting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We quantify sequence diversity using the **Shannon entropy** of the
sequence distribution,

.. math::

   H[p] = -\sum_s p(s)\ln p(s),

where :math:`p(s)` is the probability of drawing sequence :math:`s`.
We use natural logarithms, so entropy is measured in nats. In the
absence of constraints, entropy is maximized when all sequences are
equally likely.

Let :math:`\phi(s)` denote the trait value of sequence :math:`s`.
For a target mean :math:`\phi^*` in the interior of the accessible range,
the unique maximum-entropy distribution takes the exponentially tilted form

.. math::

   p_{\beta^*}(s) \propto e^{\beta^*\phi(s)}, \qquad
   \mathbb{E}_{\beta^*}[\phi(s)] = \phi^*.

FujiSampler uses convex optimization to find the tilt :math:`\beta^*`
that gives the requested mean. A positive tilt favors larger trait
values and a negative tilt favors smaller ones. For an additive model,
the distribution
:ref:`factorizes across positions <factorization>`. Once the tilt is
known, we can draw each base independently.

.. _what-should-be-uniform:
.. _from-sequences-to-scores:
.. _from-sequences-to-trait-values:
.. _tilting-example:

Exponential tilting in sequence and trait space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Consider the 16 binary sequences of length four with trait

.. math::

   \phi(s) = s_1 + s_2 + s_3 + s_4.

To obtain the trait distribution, we sum the probabilities of
sequences with the same trait value :math:`v`.

.. math::

   \Pr_\beta(\phi=v) = \sum_{s:\,\phi(s)=v} p_\beta(s).

Move the slider to set the target mean. The fitted tilt :math:`\beta^*`
gives the maximum-entropy sequence distribution with that mean. Each
sequence has probability proportional to its tilt weight,
:math:`e^{\beta^*\phi(s)}`. The lower plot stacks the bars from the
upper plot by trait value.

.. include:: tilt.inc

At zero tilt, all 16 sequences are equally likely. A trait value of 2
is six times as likely as 0 because six sequences have :math:`\phi=2`
and only one has :math:`\phi=0`. As the target mean moves away from 2,
sequence entropy decreases, but sequences with the same trait value
remain equally likely.

.. _two-libraries-in-the-same-interval:

Region-constrained sampling
---------------------------

Suppose we want every sequence in the library to have a predicted
activity between 5 and 7.
One option is to filter the library with target mean 6.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Filter diagnostic
   :end-before: # Region-constrained library

.. code-block:: text

   Draws retained by filtering = 8,847

Filtering leaves the relative probabilities of sequences within the
interval unchanged. In this example, the positive tilt still favors
sequences with higher predicted activities.

.. _removing-the-tilt:

Removing the tilt
~~~~~~~~~~~~~~~~~

We would like to sample uniformly from all sequences with predicted
activities between 5 and 7. In principle, we could simply generate
uniformly random DNA sequences and retain those with activities in
this interval. However, very few random sequences have activities
above 5.

FujiSampler instead draws sequences from a mean-constrained distribution
with target :math:`\phi^*=5` and corresponding tilt :math:`\beta^*`.
Sequences outside the interval are discarded. Those within the interval
are retained with probability

.. math::

   P_{\mathrm{accept}}(s) = e^{\beta^*(\phi^*-\phi(s))}.

This second filtering step cancels the exponential tilt factor
:math:`e^{\beta^*\phi(s)}`, giving every sequence in the interval equal
probability. Since :math:`\beta^*>0`, choosing the lower endpoint as the
target ensures that the acceptance probability is at most one throughout
the interval.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Region-constrained library
   :end-before: # Region-spanning library

.. code-block:: text

   Proposal mean = 5.00
   Mean activity = 5.170

.. figure:: figures/lac-correction.png
   :alt: After removing the tilt, activities concentrate near 5, even though every eligible sequence has the same probability.

   Estimated activity densities for a single proposal mean of 5. Each
   panel has unit area and its own vertical scale. Shading marks [5, 7].

The mean activity is close to the lower limit because the
:ref:`genotypic density </usage/lac.ipynb#genotypic-density>`, or number
of sequences per unit of activity, is much higher near 5 than near 7.

Region-spanning sampling
------------------------

Although every eligible sequence is equally likely under region-constrained
sampling, most sampled sequences have activities near 5. To obtain
approximately uniform coverage of the interval [5, 7], FujiSampler draws
sequences from a mixture of tilted distributions with different target
means and retains only those with activities in the interval.

.. literalinclude:: choosing_a_method.py
   :language: python
   :start-after: # Region-spanning library
   :end-before: # Check the libraries

.. code-block:: text

   Targets placed = 6
   Positive weights = 3

Only three of the six components contribute to the mixture.

.. _tilted-mixtures:

Mixtures of tilted distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FujiSampler chooses a component :math:`m` with probability :math:`q_m`,
then draws a sequence from that component. If :math:`p_m(\phi)` is the
trait density of component :math:`m`, the proposal density is

.. math::

   p_{\mathrm{mix}}(\phi) = \sum_m q_m \, p_m(\phi).

Retaining only sequences with activities between 5 and 7 preserves the
shape of this density within the interval and renormalizes it to unit area.

Adaptive placement puts target means closer together where the trait
distributions are narrower. Because the component distributions differ in
width and the target means are unevenly spaced, assigning equal weights
generally produces uneven coverage. FujiSampler fits the mixture weights
so that the estimated mixture density is approximately the same at each
target mean.

.. figure:: figures/lac-mixture.png
   :alt: The weighted contributions of three tilted distributions add to a flatter curve in the interval when the weights are fitted.

   The same three components with equal weights (left) and fitted weights
   (right). Colors show the weighted activity densities. The dark curve
   shows their sum before restricting draws to the shaded interval.

Coverage is approximate. Because the probability of drawing a sequence
depends only on its trait value, the sequence distribution has maximum
entropy given the resulting trait distribution.

.. _which-method-answers-my-question:
.. _region-comparison:
.. _comparison:
.. _choosing-by-objective:
.. _check-the-returned-draws:

Comparison of sampling methods
------------------------------

.. figure:: figures/lac-region.png
   :alt: Filtering retains the central peak, uniform sequence sampling favors the low end, and region-spanning sampling covers the activity interval nearly evenly.

   Activity distributions within [5, 7] using 40 equal bins and unit area.
   The left panel shows only the 8,847 in-range draws from the original
   mean-constrained library. Each other panel shows 10,000 draws. Dotted
   lines mark contributing proposal means. The middle panel uses a different
   vertical scale.

About half the draws had predicted activities of 6 or higher in both the
filtered and region-spanning libraries. The filtered draws clustered
near 6, whereas the region-spanning draws covered the interval more
evenly. Under uniform sampling of eligible sequences, only 11 of 10,000
draws reached 6.

.. list-table::
   :class: method-comparison
   :header-rows: 1

   * - Method
     - What to specify
     - Result
   * - Mean-constrained
     - Target mean
     - The expected trait value equals the target. Individual values vary.
   * - Region-constrained
     - Allowed region
     - Every eligible sequence has equal probability.
   * - Region-spanning
     - Region to cover
     - Trait values are spread approximately evenly across the region.

See :doc:`targets-and-regions` to specify a sampling request and
:doc:`sampled-libraries` to check the returned draws.

The :doc:`lac promoter tutorial </usage/lac>` explores the entire activity
range. In :doc:`Protein GB1 </usage/gb1>`, a region specifies combinations
of binding and folding energies.
