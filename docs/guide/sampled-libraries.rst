Working with sampled libraries
==============================

Each row of a FujiSampler library pairs a sampled sequence with its
trait values. Here we check a region-spanning library of 10,000 DNA
sequences and save their predicted *lac* promoter
activities. The requested interval is [5, 7] in Z-score units relative
to uniformly random DNA.

:download:`Download the Python script <sampled_libraries.py>` to run the
checks and export the library.

.. _library-counts:

Proposed, accepted and returned draws
-------------------------------------

First check how many draws ``sample()`` returned. Here we stop early
if the fraction of accepted proposals falls below 1%.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Sample
   :end-before: # End sample

.. code-block:: text

   Draws returned = 10,000

FujiSampler generates proposals in batches. **Sampling efficiency** is
the fraction of proposals accepted, including the entire final batch.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Proposal counts
   :end-before: # End proposal counts

.. code-block:: text

   Proposed = 20,000
   Accepted = 13,578
   Sampling efficiency = 67.89%

FujiSampler selected the 10,000 returned draws uniformly at random
from the 13,578 accepted proposals. These statistics describe the most
recent call to ``sample()``.

.. _short-libraries:

Short libraries
~~~~~~~~~~~~~~~

If the running acceptance fraction falls below ``min_efficiency`` or
the time limit ``time_budget_s`` expires before the library fills,
FujiSampler issues a warning and returns the draws accepted so far.
Both checks occur after a batch. The time limit on ``sample()`` applies
to drawing sequences, separately from target placement.

Both limits default to ``None``. If no sequence satisfies the constraints,
sampling can continue indefinitely. Check the
:ref:`region and trait units <specifying-regions>` before increasing
the budget. Check the returned count before testing membership,
since ``.all()`` passes on an empty library.

.. _library-rows:

Sequences and trait values
--------------------------

The activity predicted for ``library.sequences[i]`` is stored in
``library.phi[i]``. We can check the pairing by evaluating the model
on the returned sequences.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Paired values
   :end-before: # End paired values

.. code-block:: text

   Activity of the first draw = 5.763

For :math:`N` draws of a single trait, ``library.phi`` has shape
``(N,)``. For :math:`K` traits it has shape ``(N, K)``, with columns
in model order. For example, the two columns of the bundled GB1 model
give changes in binding and folding energy relative to wild type.

For models built from :doc:`sequence blocks <additive-landscapes>`,
``library.levels`` records the chosen labels and ``library.indices``
their indices among the allowed levels of each factor. If blocks vary
in length, the assembled string may be ambiguous. In that case, use
``landscape.evaluate(levels=library.levels)`` and save the labels.

.. _checking-coverage:

Validating a sampled library
----------------------------

For either region sampler, check that every draw lies in the requested
region. For a region-spanning library, also inspect how the draws cover
the region. Here we divide the activity interval into four equal parts.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Check coverage
   :end-before: # End check coverage

.. code-block:: text

   5.0–5.5   2,320 draws
   5.5–6.0   2,646 draws
   6.0–6.5   2,534 draws
   6.5–7.0   2,500 draws

The four intervals contain between 23.2% and 26.5% of the draws each,
compared with 25% expected under uniform coverage. Region-spanning
sampling aims for approximate coverage. Check it at the resolution
your analysis requires.

The :ref:`region-constrained library <comparison>` passes the same
membership check, yet only 11 of its 10,000 draws have activities of 6 or higher.
Under uniform sampling of eligible sequences, the number of draws in
each interval reflects the number of sequences there.

For two traits, inspect their joint distribution as in the
:doc:`GB1 tutorial </usage/gb1>`. Separate histograms can obscure gaps
in the combinations of trait values sampled.

For a mean-constrained library, compare ``library.phi.mean(axis=0)``
with the requested mean for each trait. For independent draws, the
standard error of each sample mean is estimated by the sample standard
deviation of that trait divided by :math:`\sqrt{N}`.

Repeated sequences
------------------

FujiSampler samples with replacement. A sequence can occur more than
once, especially near the accessible limits of a trait.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Repeats
   :end-before: # End repeats

.. code-block:: text

   Distinct sequences = 10,000

All draws were distinct in this interval. In the
:ref:`full-range lac library </usage/lac.ipynb#repeated-sequences>`,
60,000 draws yielded 59,973 distinct sequences. Removing repeated draws
would give each distinct sequence equal weight when calculating the mean,
regardless of how often it was sampled.

Exporting a library
-------------------

Keep one row per draw. A draw identifier lets us link each sequence to
later measurements even if the same sequence appears more than once.

.. literalinclude:: sampled_libraries.py
   :language: python
   :start-after: # Export
   :end-before: # End export

To reproduce the library, keep the model, trait order and units,
FujiSampler version, sampling arguments and random seeds with the file.
For :ref:`stochastic target placement <target-placement>`, record both
the placement seed and the sampling seed.
