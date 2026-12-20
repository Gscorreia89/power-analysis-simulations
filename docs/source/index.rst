power-analysis-simulations
==========================

Code library for the generation of artificial data and the simulation of statistical effects, for power
analysis and algorithm benchmark. It implements and extends the methods described in *Power Analysis and
Sample Size Determination in Metabolic Phenotyping* (Blaise et al., Analytical Chemistry, 2016).

A power analysis by simulation has four steps:

1. A generative model is fitted to a pilot dataset and a large pool of artificial samples is simulated from it.
2. Samples are drawn from the pool, split in two groups, and an effect of known size is added to one of them.
3. The data are analysed (one test per variable, or a PLS-DA model).
4. The result is scored against the effect which was added.

Steps 2 to 4 are repeated for every combination of effect size and sample size. The function
:func:`~power_analysis_simulations.analysis.power_analysis` does all of this. The functions of each step can also be used on their
own to benchmark other methods.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   usage
   simulation
   api

Installation
------------

Python 3.12 or later is required. Clone the repository and, from its folder::

    pip install .

This also installs pyChemometrics (used by the PLS-DA and PLS regression analyses) and matplotlib (used by the
plots). ``pip install ".[test]"`` adds what is needed to run the tests with ``pytest``, and
``pip install ".[docs]"`` to build this documentation.

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
