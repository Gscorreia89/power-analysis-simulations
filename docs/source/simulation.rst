Simulation models
=================

The artificial data are simulated from a model fitted to the data provided. The ``simmodel`` argument of
``power_analysis`` selects the model, and each one can also be called directly. They all return the
simulated data and (unless ``return_correlation=False``) the correlation matrix of the model.

Which model to use
------------------

``'lognormal'`` (:func:`~power_analysis_simulations.simulation.lognormal.simulateLogNormal`, default)
    Multivariate log-normal distribution: the logarithm of the data is simulated from a multivariate normal
    distribution with its mean and covariance. The fastest model, and suitable for positive, right-skewed
    data.

    The logarithm is taken after adding an ``offset``. By default this is 0 when all the values are
    positive. If there are zeros or negative values it is ``1 - minimum``, so that the smallest value becomes
    1. The offset depends on the scale of the data: when the values are much smaller than 1, adding an offset
    close to 1 makes the simulated data practically normal and not log-normal. In that case rescale the
    data, set ``offset``, or use another model.

``'zeroinflated'`` (:func:`~power_analysis_simulations.simulation.zero_inflated.simulateZeroInflated`)
    For data without negative values where variables are exactly 0 in part of the samples (for example
    values below the limit of detection). Each variable is 0 with the proportion found in the data, and the
    values above 0 follow a generalised log-normal distribution. The correlation between variables is
    estimated taking the zeros into account. Fitting takes longer than the other models, with the number of
    pairs of variables which have zeros.

``'kdecopula'`` (:func:`~power_analysis_simulations.simulation.kde_copula.simulateKDECopula`)
    The distribution of each variable is a kernel density estimate, so it can have any shape (for example
    two modes). For data without negative values the estimate is reflected at 0, so that no negative values
    are simulated, and the proportion of exact zeros of each variable is kept (``zero_inflated``). The
    simulated values always stay close to the range of the data provided. The correlations of the variables
    with zeros are estimated as in the zero-inflated model, because the correlation of the ranks is too weak
    when many values are tied. With thousands of variables this takes longer, and ``censored_zeros=False``
    skips it.

Covariance
----------

``covtype`` selects how the covariance between variables is estimated:

* ``'Estimate'``: the sample covariance.
* ``'ShrinkageLedoitWolf'`` and ``'ShrinkageOAS'``: the correlations of the sample covariance are shrunk
  towards no correlation, by the Ledoit-Wolf or the OAS coefficient of the variables scaled to unit variance.
* ``'Diagonal'``: no correlation between variables.

All of them give each variable the same variance, the one of the sample covariance.

With fewer samples than variables the sample covariance does not have full rank: the simulated samples are
all combinations of the samples provided, and have no variation in any other direction. The shrinkage
estimators add independent variation to every variable, in proportion to its own variance, and do not have
this limitation. In exchange the correlations simulated are weaker than those of the data, by the shrinkage
coefficient (which is larger with few samples and many variables).

The log-normal and the kernel density models never calculate the variables by variables covariance matrix
to simulate. The samples are drawn directly from the centred data, which gives exactly the same
distribution and makes thousands of variables practical (see :func:`~power_analysis_simulations.simulation.copulas.covariance_factor`).

Dependence between variables
----------------------------

``copula='gaussian'`` (default) is the dependence of a multivariate normal distribution. With ``copula='t'``
extreme values of different variables occur together more often. Its degrees of freedom are estimated from
the data (:func:`~power_analysis_simulations.simulation.copulas.estimate_t_copula_df_from_data`) or set with ``copula_df``: small values mean
stronger dependence in the extremes, and large values approach the Gaussian copula.

Adding effects
--------------

:func:`~power_analysis_simulations.effects.effect_cohen_d` adds an effect, as Cohen's d, to the variables and samples selected of
a data matrix. The matrix is modified in place.
