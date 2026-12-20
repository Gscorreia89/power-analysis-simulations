# power-simulator

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Gscorreia89/power-analysis-simulations/master/docs/source/_static/power_simulator_logo_dark.svg">
  <img src="https://raw.githubusercontent.com/Gscorreia89/power-analysis-simulations/master/docs/source/_static/power_simulator_logo.svg" alt="power-simulator logo" width="120" align="right">
</picture>

[![build](https://github.com/Gscorreia89/power-analysis-simulations/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/Gscorreia89/power-analysis-simulations/actions/workflows/tests.yml) ![Python 3.12 to 3.14](https://img.shields.io/badge/python-3.12--3.14-blue.svg) [![codecov](https://codecov.io/gh/Gscorreia89/power-analysis-simulations/branch/master/graph/badge.svg)](https://codecov.io/gh/Gscorreia89/power-analysis-simulations) [![Documentation Status](https://readthedocs.org/projects/power-analysis-simulations/badge/?version=latest)](https://power-analysis-simulations.readthedocs.io/en/latest/) [![DOI](https://zenodo.org/badge/github/116016220.svg)](https://doi.org/10.5281/zenodo.25438584) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Code library for generation of artificial data and simulation of statistical effects for power analysis and algorithm benchmark.

Implementation and extension of the methods described in:

> Blaise, B. J.; Correia, G.; Tin, A.; Young, J. H.; Vergnaud, A.-C.; Lewis, M.; Pearce, J. T. M.; Elliott, P.;
> Nicholson, J. K.; Holmes, E.; Ebbels, T. M. D. Power Analysis and Sample Size Determination in Metabolic
> Phenotyping. *Analytical Chemistry* **2016**, 88 (10), 5179–5188.
> [https://doi.org/10.1021/acs.analchem.6b00188](https://doi.org/10.1021/acs.analchem.6b00188)

The package is `power_simulator` (in `src`):

| Module | Contents |
|---|---|
| `analysis` | `power_analysis`: the complete power analysis for a grid of effect and sample sizes |
| `workers` | The simulation of each type of analysis (ANOVA, regressions, PLS-DA) |
| `simulation` | Generative models fitted to a dataset: `lognormal`, `zero_inflated`, `kde_copula`, and `copulas` |
| `effects` | Addition of effects to a data matrix and simulation of outcomes |
| `regression` | The regression tests used by the workers |
| `scoring` | Scoring of the results against the effects which were added |
| `plotting` | Plots of the output of `power_analysis` |

The simulation, effect and scoring functions can be re-used and mixed to develop simulation procedures to
benchmark algorithms. The main functions can be imported from the package directly, for example
`from power_simulator import power_analysis, simulateLogNormal`.

## Installation instructions
Python 3.12 or later is required. Clone the repository and, from its folder, use pip:

    pip install .

To run the tests:

    pip install ".[test]"
    pytest

The documentation is in `docs/source`. To build it:

    pip install ".[docs]"
    python -m sphinx -b html docs/source docs/_build/html

## Quick start
`examples/quicktest.py` runs a small ANOVA power analysis on the tutorial dataset:

    python examples/quicktest.py

The main function is `power_analysis`:

    import numpy as np
    from power_simulator import power_analysis

    data = np.genfromtxt('TutorialData.csv', delimiter=',')   # samples in rows, variables in columns
    results = power_analysis(data[:, :10], effect_size=[0.2, 0.5, 0.8], sample_size=[20, 50, 100],
                             n_repeats=15, random_state=0)
    # power for the first variable: one row per effect size, one column per sample size
    print(results[0]['True Positive Rate'].mean(axis=2))

   - `effect_size` is Cohen's d.
   - `sample_size` is the number of samples **per group** (the total is twice this value), except for
     the linear regression models, which have no groups.
   - The output is a list with one dictionary per variable calculated. Each has one array per metric
     (`'True Positive Rate'`, `'False Positive Rate'`, `'False Discovery Rate'`, ...) of shape
     (effect sizes, sample sizes, repeats).

## Simulation models
`power_analysis` simulates the data with the model selected in its `simmodel` argument:

   - `lognormal` (default) - multivariate log-normal distribution (`simulation/lognormal.py`).
   - `zeroinflated` - for data with variables which are exactly 0 in part of the samples. Zero-inflated
     generalised log-normal distribution for each variable, with a Gaussian copula (`simulation/zero_inflated.py`).
   - `kdecopula` - kernel density estimate of the distribution of each variable, with a Gaussian copula
     (`simulation/kde_copula.py`).

All the models can use either a Gaussian copula (default) or a Student t copula (`copula='t'`) for the dependence
between variables (`simulation/copulas.py`).

## Analysis models
The `model` argument of `power_analysis` selects the analysis which is simulated:

   - `ANOVA` (default) - one test per variable, optionally also scored after a multiple testing correction
     (`multiple_testing_correction='bonferroni'`, `'fdr_bh'` or `'fdr_by'`).
   - `Logistic Regression` - one logistic regression per variable, for 2 groups. The effect size is Cohen's d or,
     with `effect_size_type='odds_ratio'`, the odds ratio per standard deviation of the variable.
   - `Linear Regression` - one linear regression per variable, for a continuous outcome. The effect size is the
     correlation between the variable and the outcome, and the sample size is the total number of samples.
   - `Multivariate Linear Regression` - a single linear regression of a continuous outcome on several variables
     together (`predictors` argument). The effect size is the R2 of the outcome, and the sample size is the
     total number of samples. Scores the test of each coefficient and the F test of the whole model.
   - `PLS Regression` - prediction of a continuous outcome in an independent test set with a PLS regression
     model. The effect size is the R2 of the outcome. Scores the significance of the predictions and their Q2.
     Uses pyChemometrics, like `PLS-DA`.
   - `PLS-DA` - classification of the samples of an independent test set with a PLS-DA model of the
     [pyChemometrics](https://github.com/Gscorreia89/pyChemometrics) package, which is installed with this one.

`variables_to_calculate` selects the variables (one at a time) or signatures (sets of variables modified together)
to calculate. The `plotting` module has plots of the results (`plot_metric_heatmap`, `plot_metric_curve` and
`plot_metric_spectrum`). `metric_interval` gives the confidence interval of a metric, which shows how precise
it is with the number of repeats used.

## Large datasets
   - The `lognormal` and `kdecopula` models simulate without the variables by variables covariance matrix, so
     thousands of variables take seconds.
   - The simulated data can be made once and used in several calls (`simulated_data` argument of
     `power_analysis`).
   - An ANOVA power analysis of every variable grows with the square of the number of variables. With
     thousands of variables, select the ones of interest with `variables_to_calculate`.
