"""
Generation of artificial data and simulation of statistical effects, for power analysis and algorithm
benchmark.

 - analysis: power_analysis, the complete power analysis for a grid of effect and sample sizes.
 - workers: the simulation of each type of analysis (ANOVA, regressions, PLS-DA).
 - simulation: generative models fitted to a dataset (log-normal, zero-inflated, kernel density with copula).
 - effects: addition of effects to a data matrix and simulation of outcomes.
 - regression: the regression tests used by the workers.
 - scoring: scoring of the results against the effects which were added.
 - plotting: plots of the output of power_analysis (requires matplotlib).
"""
from importlib.metadata import PackageNotFoundError, version

from power_analysis_simulations.analysis import power_analysis
from power_analysis_simulations.workers import power_analysis_types
from power_analysis_simulations.scoring import score_metrics, metric_interval
from power_analysis_simulations.simulation import (simulateLogNormal, simulateZeroInflated, simulateKDECopula,
                                                   fitZeroInflated, sampleZeroInflated, fitKDECopula,
                                                   sampleKDECopula)
from power_analysis_simulations.plotting import plot_metric_heatmap, plot_metric_curve, plot_metric_spectrum

try:
    __version__ = version('power-analysis-simulations')
except PackageNotFoundError:
    # running from the source folder, without installing
    __version__ = 'unknown'

__all__ = ['power_analysis', 'power_analysis_types', 'score_metrics', 'metric_interval', 'simulateLogNormal', 'simulateZeroInflated',
           'simulateKDECopula', 'fitZeroInflated', 'sampleZeroInflated', 'fitKDECopula', 'sampleKDECopula',
           'plot_metric_heatmap', 'plot_metric_curve', 'plot_metric_spectrum', '__version__']
