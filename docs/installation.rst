Installation
============

FujiSampler requires Python 3.10 or later. The package on
`PyPI <https://pypi.org/project/fujisampler/>`_ includes the *lac*
promoter and GB1 models.

Choose an environment
---------------------

A fresh environment keeps the examples separate from your other projects.
If you use Conda, you can create one with the following commands.

.. code-block:: console

   $ conda create -n fuji-examples python=3.10 pip
   $ conda activate fuji-examples

Install FujiSampler
-------------------

To run the :doc:`Quickstart <usage/quickstart>` and the tutorials, install
FujiSampler with Jupyter and Matplotlib.

.. code-block:: console

   $ python -m pip install "fujisampler[notebooks]"

If you only need the Python package, run ``python -m pip install fujisampler``.

.. _check-installation:

Check the installation
----------------------

Run this code in the Python session or notebook kernel you plan to use.

.. code-block:: python

   import sys
   from importlib.metadata import version

   import fujisampler

   print(sys.executable)
   print(version("fujisampler"))
   print(fujisampler.__file__)
   landscape, wt = fujisampler.load_lac()
   print(len(wt))

The first three lines identify your Python interpreter, the installed
version and the package location. The last line should print ``75``,
the length of the wild-type *lac* promoter sequence in the example.

If the paths are unexpected, check that your notebook kernel uses the
environment where you installed FujiSampler.

:download:`Download the Quickstart notebook <usage/quickstart.ipynb>`.
In the directory where you saved it, run ``jupyter lab`` and open
``quickstart.ipynb``.
