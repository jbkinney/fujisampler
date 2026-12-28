=============================================================================================
FujiSampler: ultrafast design of maximally diverse sequences satisfying additive constraints
=============================================================================================

``FujiSampler`` is a Python package that generates sequences with user-specified
values for one or more additive traits, but which are otherwise maximally random.
It identifies an exponentially *tilted* sequence distribution centered on the
desired trait values using convex optimization---no iterative exploration of
sequence space---and then samples sequences from it. The resulting libraries are
provably drawn from a maximum-entropy distribution, i.e. they are maximally
diverse given the marginal distribution of their trait values.

Background
==========

Sequence-to-function models are increasingly used to design proteins and
cis-regulatory elements with desired properties. When the trait of interest is
an approximately additive ("Mount Fuji") function of sequence, FujiSampler can
rapidly and reliably design maximally diverse libraries with specified trait
values---including simultaneous constraints on multiple traits, such as the
folding and binding energies of a protein.

- Justin B. Kinney (2026). FujiSampler: ultrafast design of maximally diverse
  sequences satisfying one or more additive constraints.

The source code is available on `GitHub <https://github.com/jbkinney/fujisampler>`_.

Installation
============

FujiSampler requires Python 3.10 or later. Install the latest release from
`PyPI <https://pypi.org/project/fujisampler/>`_ with the following command.

.. code-block:: bash

   pip install fujisampler

The tutorials also use Matplotlib. To run the examples, install the optional
notebook dependencies.

.. code-block:: bash

   pip install "fujisampler[notebooks]"

.. toctree::
        :maxdepth: 1
        :caption: Table of Contents

        usage/quickstart.ipynb
        usage/lac.ipynb
        usage/gb1.ipynb
        api
