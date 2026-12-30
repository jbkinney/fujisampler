Additive landscapes
===================

An additive model assigns a trait value to each sequence by summing
contributions from individual positions. In such a model, the effect of
a substitution is independent of the sequence at other positions.

.. _the-effect-of-a-substitution:

Additivity is an assumption about the trait we model. For example, the
:doc:`GB1 model </usage/gb1>` treats folding and binding energies as
additive. The fraction of protein bound to IgG depends nonlinearly on
both energies.

Biological sequence–function relationships are often well approximated by
additive models only in localized regions of sequence space. Predictions
for sequences far from those used to fit the model should therefore be
interpreted with caution.

.. _alphabet-order:
.. _two-position-model:

Reading a coefficient table
---------------------------

For a sequence :math:`s`, let :math:`x_{lc}(s)` be 1 if character
:math:`c` occurs at position :math:`l`, and 0 otherwise. With intercept
:math:`\theta_0` and coefficients :math:`\theta_{lc}`, the trait value is

.. math::

   \phi(s) = \theta_0 + \sum_{l,c} \theta_{lc} x_{lc}(s).

The table below shows the first three rows of the *lac* promoter
coefficient matrix :math:`\theta`, rounded to four decimal places. Each
column corresponds to a base in the model's alphabet. Bold entries give
the contributions of the wild-type bases.

.. list-table::
   :class: coefficients
   :header-rows: 1

   * - Position
     - A
     - C
     - G
     - T
   * - −75
     - **0.0115**
     - −0.0148
     - −0.0060
     - 0.0093
   * - −74
     - **0.0646**
     - −0.0476
     - −0.0391
     - 0.0222
   * - −73
     - 0.0972
     - −0.1016
     - −0.0281
     - **0.0325**

The model has zero intercept. Summing the contributions of the 75
wild-type bases gives the predicted activity of 5.05 reported in the
:doc:`Quickstart </usage/quickstart>`.

.. _factorization:

Factorization of the tilted distribution
----------------------------------------

In :ref:`mean-constrained sampling <tilting>`, the probability of a
sequence is proportional to :math:`e^{\beta\phi(s)}`, where the tilt
:math:`\beta` sets the expected trait value. Exponentiating a sum gives a
product, so we can choose the characters independently. The probability
of choosing character :math:`c` at position :math:`l` is

.. math::

   p_\beta(c\mid l) =
   \frac{e^{\beta\theta_{lc}}}{\sum_{c'} e^{\beta\theta_{lc'}}}.

The sum runs over allowed characters :math:`c'` at that position. At zero
tilt these characters are equally likely. A positive tilt favors larger
contributions. The intercept cancels in the normalization.

Using your own additive model
-----------------------------

Pass an :math:`L \times C` array as ``theta`` to
:class:`~fujisampler.Landscape`, where :math:`L` is the sequence length
and :math:`C` is the alphabet size. The order of ``alphabet`` must match
the columns of the array. For example, we can reconstruct the bundled
model from its CSV file and check that both models predict the same
wild-type activity.

.. code-block:: python

   from importlib.resources import files
   import numpy as np
   import pandas as pd
   import fujisampler

   table = files("fujisampler.data").joinpath("lac_theta.csv")
   model = pd.read_csv(table, index_col="position")
   landscape = fujisampler.Landscape(
       theta=model.to_numpy(copy=True), alphabet=list(model.columns)
   )

   original, wt = fujisampler.load_lac()
   wt_activity = landscape.evaluate(seq=wt)
   assert np.isclose(wt_activity, original.evaluate(seq=wt))
   print(f"Wild-type activity = {wt_activity:.2f}")

.. code-block:: text

   Wild-type activity = 5.05

.. _model-intercept:
.. _where-does-the-intercept-go:

Intercepts
~~~~~~~~~~

``Landscape`` sums the selected coefficients. For a nonzero intercept,
add :math:`\theta_0/L` to every entry of the matrix before constructing
the landscape. Alternatively, keep the intercept separate, subtract it
from all targets and region boundaries, and add it to the returned
trait values.

Allowed symbols
~~~~~~~~~~~~~~~

A character with a zero coefficient is allowed at that position and
contributes zero to the trait. A ``NaN`` excludes it. The exclusions must
agree across traits. If you change a table, edit a copy and construct a
new landscape. The original array may still be used by an existing landscape.

.. _scoring-several-traits:

Modeling several traits
-----------------------

For :math:`K` traits, pass a list of :math:`K` coefficient matrices as
``thetas``, all with the same position and alphabet order. For :math:`N`
draws, ``library.phi`` has shape ``(N, K)`` with columns in trait order.
For a single trait its shape is ``(N,)``.

Traits can be correlated. To constrain their means separately, the traits
must be **affinely independent**. If the second trait is twice the first
plus a constant for every sequence, fixing the first mean also fixes the
second. Omit the redundant trait.

A target mean need not be attainable by any individual sequence. For
example, a mean Hamming distance of 2.5 substitutions is possible even
though every sequence has an integer distance. With two traits, choose
a mean pair inside the boundary returned by ``landscape.boundary()``.
Checking the range of each trait separately can miss impossible combinations,
as the :ref:`GB1 example <feasible-means>` illustrates.

Factors and levels
------------------

A **factor** is one independently selectable unit of an additive model.
Its alternatives are called **levels**. In the promoter model each
position is a factor with four levels. A level can also represent a
whole sequence block. If the alternatives differ in length, pass the
chosen labels as ``levels`` to :meth:`~fujisampler.Landscape.evaluate`
and use :meth:`~fujisampler.Landscape.assemble` to obtain the sequence.
