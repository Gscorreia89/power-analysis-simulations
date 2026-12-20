Running a power analysis
========================

A first example
---------------

.. code-block:: python

    import numpy as np
    from power_analysis_simulations import power_analysis

    data = np.genfromtxt('TutorialData.csv', delimiter=',')   # samples in rows, variables in columns

    effect_size = np.array([0.2, 0.5, 0.8])
    sample_size = np.array([20, 50, 100])

    results = power_analysis(data[:, :10], effect_size, sample_size, alpha=0.05,
                             n_repeats=15, random_state=0)

    # power for the first variable: one row per effect size, one column per sample size
    print(results[0]['True Positive Rate'].mean(axis=2))

On platforms where new processes are started by importing the script (Windows and macOS), call
``power_analysis`` from inside an ``if __name__ == "__main__":`` block, as in ``examples/quicktest.py``.

What the arguments mean
-----------------------

``effect_size``
    Cohen's d: the difference between the means of the two groups, in units of the standard deviation of the
    variable. The shift added to a variable is the effect size times its standard deviation in the whole
    simulated data (the population the samples are drawn from), so that the power agrees with the usual
    formulas also with few samples.
    For ``model='Linear Regression'`` it is the correlation with the outcome, for
    ``model='Multivariate Linear Regression'`` and ``'PLS Regression'`` it is the R2 of the outcome, and for
    ``model='Logistic Regression'`` it can also be an odds ratio (see below).

``sample_size``
    Number of samples **per group**. The analysis uses two groups, so the total number of samples is twice
    this value. ``class_balance`` (default 0.5) is the share of those samples which receives the effect.
    The exceptions are the models of a continuous outcome (``'Linear Regression'``,
    ``'Multivariate Linear Regression'`` and ``'PLS Regression'``), which have no groups: there it is the total
    number of samples.

``n_repeats``
    Number of times each combination of effect and sample size is repeated, with new samples each time.
    The metrics are averages over the repeats, so their precision depends on it: for one variable, a power
    of 0.8 estimated with 10 repeats has a standard error of 0.13, and with 100 repeats of 0.04. Averages
    over many variables are more precise.

``random_state``
    Seed. The same seed gives the same results for any value of ``n_jobs``.

``variables_to_calculate``
    Which variables receive the effect:

    * ``None`` (default): every variable, one at a time.
    * an index or a vector of indices: only those variables, one at a time.
    * a matrix of indices, or a list of vectors of indices: one *signature* per row. All the variables of a
      signature are modified together.

``modification_type``
    Which other variables are modified with the one requested:

    * ``'correlation'`` (default): every variable whose absolute correlation with it is at least
      ``weight_threshold`` (default 0.8) receives the same effect, in the opposite direction when its
      correlation is negative.
    * ``'correlation_weighted'``: the same, with the effect of each variable multiplied by its correlation.
    * ``'specified'``: only the variables requested.
    * ``'proportion'``: a random proportion of the variables, selected again in each repeat.

Types of analysis
-----------------

``model='ANOVA'`` (default)
    One test per variable, in two groups. A variable is a true positive when it was modified and its
    p-value is below ``alpha``. With ``multiple_testing_correction='bonferroni'``, ``'fdr_bh'`` or
    ``'fdr_by'`` the results are also scored after adjusting the p-values of all the variables in the data.

``model='Logistic Regression'``
    The data are simulated as for the ANOVA (two groups, the effect added to one of them), and each variable
    is tested with a logistic regression of the group on the variable. The test is the likelihood ratio test,
    or the Wald test with ``test='wald'``. The effect size is Cohen's d or, with
    ``effect_size_type='odds_ratio'``, the odds ratio per standard deviation of the variable (the standard
    deviation inside each group). The two are equivalent: a difference of d standard deviations between
    groups is an odds ratio of exp(d). With one variable per model and no other covariates, the power is
    very close to the power of the ANOVA.

``model='Linear Regression'``
    For a continuous outcome. In each repeat an outcome with a normal distribution is simulated, a linear
    dependence on it is added to the variables to modify, and each variable is tested against the outcome
    with a simple linear regression. The effect size is the correlation between the variable and the outcome
    (between -1 and 1), which is also the standardized regression coefficient; its square is the R2. The
    sample size is the total number of samples.

``model='Multivariate Linear Regression'``
    A single linear regression of a continuous outcome on several variables together (multiple regression).
    In each repeat an outcome is simulated which depends on the variables requested (the data are not
    modified), and it is regressed on all the ``predictors`` of the model (default: every variable, which
    requires more samples than variables). The effect size is the R2: the proportion of the variance of the
    outcome explained by the variables it depends on. The sample size is the total number of samples.

    Each coefficient is tested given all the other predictors, and these tests are scored like those of the
    other models, over the predictors: a true positive is a variable the outcome depends on with a
    significant coefficient. The results also have ``'Model Significant'``, whose mean over the repeats is
    the power of the F test of the whole model, and the ``'R2'`` of the model fitted. Here
    ``modification_type`` is ``'specified'`` by default: a predictor which is only correlated with a variable
    the outcome depends on is not expected to be found, and such predictors lower the power.

    .. code-block:: python

        results = power_analysis(data, effect_size=[0.1, 0.2, 0.4], sample_size=[30, 60, 120],
                                 model='Multivariate Linear Regression',
                                 variables_to_calculate=[[0, 3]],      # the outcome depends on these two
                                 predictors=[0, 1, 2, 3, 4, 5])        # the variables in the model
        print(results[0]['Model Significant'].mean(axis=2))

``model='PLS Regression'``
    Prediction of a continuous outcome with a PLS regression model (pyChemometrics). As in the multivariate
    linear regression, an outcome is simulated which depends on the variables requested, the effect size is
    the R2 of the outcome and ``modification_type`` is ``'specified'`` by default. The model is fitted to a
    training set (the sample size is its total number of samples) and predicts an independent test set
    (``test_set_proportion``). ``n_components``, ``n_components_criteria`` and ``xscaler`` work as for the
    PLS-DA, and ``yscaler`` sets the scaling of the outcome.

    The results are ``'Model Significant'`` (1 when the predictions of the test set have a significant
    positive correlation with the outcome; its mean over the repeats is the power), ``'Q2'`` of the test set
    (it cannot exceed the effect size), ``'Correlation'``, ``'RMSE'`` and ``'Number of Components'``.

    .. code-block:: python

        results = power_analysis(data, effect_size=[0.2, 0.4, 0.6], sample_size=[30, 60, 120],
                                 model='PLS Regression', variables_to_calculate=[[0, 3, 7]], n_components=2)
        plot_metric_heatmap(results, metric='Model Significant')
        plot_metric_heatmap(results, metric='Q2', contour_level=0.3)

The univariate regression models and the multivariate linear regression accept
``multiple_testing_correction``, like the ANOVA.

``model='PLS-DA'``
    A PLS-DA model is fitted to a training set and used to classify the samples of an independent test set
    which received the same effect. The scores are about samples and not about variables: without any effect
    the accuracy is expected to be around 0.5. ``n_components`` sets the number of components,
    ``n_components_criteria='scree'`` selects it by cross-validation in each repeat and
    ``test_set_proportion`` sets the size of the test set. The model is the one of pyChemometrics.

The results
-----------

``power_analysis`` returns a list with one dictionary per variable or signature calculated. Each has:

* one array per metric in :data:`~power_analysis_simulations.scoring.score_metrics` (``'True Positive Rate'``, which is the power,
  ``'False Positive Rate'``, ``'False Discovery Rate'``, ``'Accuracy'``, ``'F1'`` and others), of shape
  (number of effect sizes, number of sample sizes, ``n_repeats``);
* ``'Effect Size'`` and ``'Sample Size'``, the values tested;
* for the ANOVA and the regressions with a multiple testing correction, ``'Adjusted'``: another dictionary with the same
  metrics after the correction, and the ``'Method'`` used;
* for the PLS-DA, ``'Number of Components'`` (same shape as the metrics) and ``'Test Set Size'``.

A metric which cannot be calculated in a repeat (for example the False Discovery Rate when nothing is
significant) is given as 0.

Precision of the results
------------------------

The metrics are averages over a limited number of repeats.
:func:`~power_analysis_simulations.scoring.metric_interval` returns the mean of a metric and its confidence
interval, for one variable or for the mean of all of them:

.. code-block:: python

    from power_analysis_simulations import metric_interval

    interval = metric_interval(results, 'True Positive Rate', which_var=0)
    print(interval['mean'], interval['lower'], interval['upper'])

``plot_metric_curve`` draws this interval as a band, and ``plot_metric_heatmap(results, show_interval=True)``
writes it in each cell. If the intervals are too wide to answer the question, increase ``n_repeats``: their
width decreases with its square root.

Plots
-----

The ``plotting`` module has three plots of the output of ``power_analysis``:

.. code-block:: python

    from power_analysis_simulations import plot_metric_heatmap, plot_metric_curve, plot_metric_spectrum

    # one variable or signature: effect size against sample size, with a line at 0.8
    plot_metric_heatmap(results, which_var=0, metric='True Positive Rate')

    # mean of all the variables against the sample size, for one effect size
    plot_metric_curve(results, fixed_effect_size=0.5)

    # one value per variable, coloured over a reference spectrum
    plot_metric_spectrum(results, ref_spectrum=np.median(data[:, :10], axis=0), xvar=np.arange(10),
                         effect_size=0.5, sample_size=50)

``plot_multiple_testing=True`` plots the results after the multiple testing correction.

Speed
-----

* The effect and sample size combinations, or the variables when there are many, are calculated in
  parallel. ``n_jobs`` sets the number of processes (default: all the CPUs), and is also used to fit the
  ``'kdecopula'`` and ``'zeroinflated'`` simulation models. The results do not depend on it. With thousands
  of variables the calculations are limited by the speed of the memory more than by the number of
  processors, so the gain from more processes levels off quickly (on a 6 core computer, about 2 times).
* The data can be simulated once and used in several calls, with the ``simulated_data`` argument. The
  calls then also use exactly the same artificial samples:

  .. code-block:: python

      from power_analysis_simulations import simulateLogNormal

      simulated = simulateLogNormal(data, 'Estimate', 5000, random_state=0, return_correlation=False)[0]

      anova = power_analysis(None, effect_size, sample_size, simulated_data=simulated,
                             variables_to_calculate=[0, 5], multiple_testing_correction='fdr_by')
      plsda = power_analysis(None, effect_size, sample_size, simulated_data=simulated, model='PLS-DA',
                             variables_to_calculate=[np.arange(10)], n_components=2)

* The time of an ANOVA power analysis grows with the square of the number of variables when every variable
  is calculated: each one in turn receives the effect and all of them are tested. With thousands of
  variables, select the variables or signatures of interest with ``variables_to_calculate``.
