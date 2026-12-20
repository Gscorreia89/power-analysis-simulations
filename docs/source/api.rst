Reference
=========

Power analysis
--------------

.. autofunction:: power_analysis_simulations.analysis.power_analysis

.. autofunction:: power_analysis_simulations.workers.anova_oneway_simulation

.. autofunction:: power_analysis_simulations.workers.linear_regression_simulation

.. autofunction:: power_analysis_simulations.workers.logistic_regression_simulation

.. autofunction:: power_analysis_simulations.workers.linear_regression_multivariate_simulation

.. autofunction:: power_analysis_simulations.workers.plsda_simulation

.. autofunction:: power_analysis_simulations.workers.pls_regression_simulation

Simulation of data
------------------

.. autofunction:: power_analysis_simulations.simulation.lognormal.simulateLogNormal

.. autofunction:: power_analysis_simulations.simulation.zero_inflated.simulateZeroInflated

.. autofunction:: power_analysis_simulations.simulation.zero_inflated.fitZeroInflated

.. autofunction:: power_analysis_simulations.simulation.zero_inflated.sampleZeroInflated

.. autofunction:: power_analysis_simulations.simulation.kde_copula.simulateKDECopula

.. autofunction:: power_analysis_simulations.simulation.kde_copula.fitKDECopula

.. autofunction:: power_analysis_simulations.simulation.kde_copula.sampleKDECopula

Covariance and copulas
----------------------

.. autofunction:: power_analysis_simulations.simulation.copulas.covariance_factor

.. autofunction:: power_analysis_simulations.simulation.copulas.draw_from_factor

.. autofunction:: power_analysis_simulations.simulation.copulas.copula_uniforms

.. autofunction:: power_analysis_simulations.simulation.copulas.estimate_t_copula_df_from_data

Simulation of effects
---------------------

.. autofunction:: power_analysis_simulations.effects.effect_cohen_d

.. autofunction:: power_analysis_simulations.effects.effect_correlation

.. autofunction:: power_analysis_simulations.effects.outcome_multiple_regression

Regression tests
----------------

.. autofunction:: power_analysis_simulations.regression.oneway_anova_pvalues

.. autofunction:: power_analysis_simulations.regression.univariate_linear_pvalues

.. autofunction:: power_analysis_simulations.regression.univariate_logistic_pvalues

.. autofunction:: power_analysis_simulations.regression.multiple_linear_regression

Scoring
-------

.. py:data:: power_analysis_simulations.scoring.score_metrics

   Names of the metrics calculated by the scoring functions: True Positive Rate, False Positive Rate,
   True Negative Rate, False Negative Rate, Positive Predictive Value, Negative Predictive Value,
   False Discovery Rate, False Omission Rate, Accuracy and F1.

.. autofunction:: power_analysis_simulations.scoring.score_confusionmetrics

.. autofunction:: power_analysis_simulations.scoring.score_classification_metrics

.. autofunction:: power_analysis_simulations.scoring.adjust_pvalues

.. autofunction:: power_analysis_simulations.scoring.metric_interval

Plots
-----

.. autofunction:: power_analysis_simulations.plotting.plot_metric_heatmap

.. autofunction:: power_analysis_simulations.plotting.plot_metric_curve

.. autofunction:: power_analysis_simulations.plotting.plot_metric_spectrum
