Reference
=========

Power analysis
--------------

.. autofunction:: power_simulator.analysis.power_analysis

.. autofunction:: power_simulator.workers.anova_oneway_simulation

.. autofunction:: power_simulator.workers.linear_regression_simulation

.. autofunction:: power_simulator.workers.logistic_regression_simulation

.. autofunction:: power_simulator.workers.linear_regression_multivariate_simulation

.. autofunction:: power_simulator.workers.plsda_simulation

.. autofunction:: power_simulator.workers.pls_regression_simulation

Simulation of data
------------------

.. autofunction:: power_simulator.simulation.lognormal.simulateLogNormal

.. autofunction:: power_simulator.simulation.zero_inflated.simulateZeroInflated

.. autofunction:: power_simulator.simulation.zero_inflated.fitZeroInflated

.. autofunction:: power_simulator.simulation.zero_inflated.sampleZeroInflated

.. autofunction:: power_simulator.simulation.kde_copula.simulateKDECopula

.. autofunction:: power_simulator.simulation.kde_copula.fitKDECopula

.. autofunction:: power_simulator.simulation.kde_copula.sampleKDECopula

Covariance and copulas
----------------------

.. autofunction:: power_simulator.simulation.copulas.covariance_factor

.. autofunction:: power_simulator.simulation.copulas.draw_from_factor

.. autofunction:: power_simulator.simulation.copulas.copula_uniforms

.. autofunction:: power_simulator.simulation.copulas.estimate_t_copula_df_from_data

Simulation of effects
---------------------

.. autofunction:: power_simulator.effects.effect_cohen_d

.. autofunction:: power_simulator.effects.effect_correlation

.. autofunction:: power_simulator.effects.outcome_multiple_regression

Regression tests
----------------

.. autofunction:: power_simulator.regression.oneway_anova_pvalues

.. autofunction:: power_simulator.regression.univariate_linear_pvalues

.. autofunction:: power_simulator.regression.univariate_logistic_pvalues

.. autofunction:: power_simulator.regression.multiple_linear_regression

Scoring
-------

.. py:data:: power_simulator.scoring.score_metrics

   Names of the metrics calculated by the scoring functions: True Positive Rate, False Positive Rate,
   True Negative Rate, False Negative Rate, Positive Predictive Value, Negative Predictive Value,
   False Discovery Rate, False Omission Rate, Accuracy and F1.

.. autofunction:: power_simulator.scoring.score_confusionmetrics

.. autofunction:: power_simulator.scoring.score_classification_metrics

.. autofunction:: power_simulator.scoring.adjust_pvalues

.. autofunction:: power_simulator.scoring.metric_interval

Plots
-----

.. autofunction:: power_simulator.plotting.plot_metric_heatmap

.. autofunction:: power_simulator.plotting.plot_metric_curve

.. autofunction:: power_simulator.plotting.plot_metric_spectrum
