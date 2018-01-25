# power-analysis-simulations
Code library for generation of artificial data and simulation of statistical effects for power analysis and algorithm benchmark.

Implementation and extension of the methods described in:

    Power Analysis and Sample Size Determination in Metabolic Phenotyping

The library is subdivided in 3 main types of functions:

   1. Data simulation - Statistical generative models that can be fitted to pre-existing datasets.
   2. Statistical effect simulation - Introduction and simulation of outcomes with certain characterististcs.
   3. Scoring - Scoring of analyses based on their confusion matrix, bias or other criteria.
   4. Integrated routines combining data simulation, statistical effect and scoring for use in power analyses.

Modules 1, 2 and 3 can be re-used and mixed to develop simulation procedures to benchmark algorithms.

Module 4 contains some pre-built routines for power calculations, based on sample and effect size combinations.

## Installation instructions
Most dependencies are met by using conda.

Clone the repository and either use:

    python setup.py install

Alternatively use pip:

    pip install /power-analysis-simulations
