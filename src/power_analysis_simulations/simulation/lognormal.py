import numpy as np
from scipy.stats import norm, t as student_t

from power_analysis_simulations.simulation.copulas import (check_copula, covariance_factor, draw_from_factor, estimate_t_copula_df_from_data,
                     factor_covariance, factor_variance)


def simulateLogNormal(data, covtype, nsamples, random_state=None, offset=None, copula='gaussian', df=None,
                      return_correlation=True):
    """

    Simulate a new dataset from a multivariate (shifted) log-normal distribution fitted to an existing data matrix.
    The model is log(data + offset) ~ multivariate normal, with the mean and covariance estimated from the data.

    The offset matters. A log-normal shape is only obtained when the offset is small compared with the values in
    the data: if it is much larger (for example the default offset of 1 with data of the order of 1e-4), then
    log(data + offset) is practically a linear function of the data and the simulated data are normally
    distributed.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns) used to fit the distribution.
    :param str covtype: Covariance estimator. One of 'Estimate' (sample covariance), 'ShrinkageLedoitWolf',
    'ShrinkageOAS' or 'Diagonal' (no correlation between variables).
    :param int nsamples: Number of samples to simulate.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param None, float or numpy.ndarray offset: Value (or one value per variable) added to the data before the
    log transform. Every value of data + offset must be greater than 0. By default no offset is used when all
    the data are greater than 0, and otherwise the data are shifted so that the smallest value becomes 1.
    :param str copula: Dependence between variables. With 'gaussian' (default), the log transformed data are
    multivariate normal. With 't', each log transformed variable is still normal, but extreme values of
    different variables occur together more often (the dependence of a multivariate Student t). See copulas.py.
    :param float df: Degrees of freedom of the 't' copula. By default, estimated from the data.
    :param bool return_correlation: If False, the correlation matrix of the simulated data is not calculated
    (it can be very large with many variables) and None is returned in its place.
    :return: Simulated data matrix and its correlation matrix (between variables).
    :rtype: tuple(numpy.ndarray, numpy.ndarray)
    """

    check_copula(copula, df)
    rng = np.random.default_rng(random_state)
    data = np.asarray(data, dtype=float)

    data_min = np.min(data)
    if offset is None:
        # Strictly positive data can be log transformed as it is. Otherwise, offset the data so that
        # the smallest value becomes 1 and the log transform is always defined
        offset = 0.0 if data_min > 0 else 1 - data_min
    offdata = data + offset
    if np.any(offdata <= 0):
        raise ValueError("Every value of data + offset must be greater than 0")

    # log on the offsetted data
    logdata = np.log(offdata)
    # Get the means
    meanslog = np.mean(logdata, axis=0)

    # Covariance of the log data, with the estimator requested, as a factor to generate the samples from
    factor, noise_sd = covariance_factor(logdata, covtype)
    latent = draw_from_factor(rng, factor, noise_sd, nsamples)

    if copula == 'gaussian':
        simData = meanslog + latent
    else:
        # Same normal distribution for each log transformed variable, with the dependence of the copula:
        # multivariate t samples (every variable of a sample divided by the same random scale)
        sdlog = np.sqrt(factor_variance(factor, noise_sd))
        varying = sdlog > 0
        if df is None:
            covlog = factor_covariance(factor, noise_sd)
            corrlog = np.eye(sdlog.size)
            corrlog[np.ix_(varying, varying)] = covlog[np.ix_(varying, varying)] / np.outer(sdlog[varying],
                                                                                             sdlog[varying])
            df = estimate_t_copula_df_from_data(data, corrlog)
        scale = np.sqrt(rng.chisquare(df, size=(nsamples, 1)) / df)
        standardized = np.divide(latent / scale, sdlog, out=np.zeros_like(latent), where=varying)
        uniform = np.clip(student_t.cdf(standardized, df), 1e-12, 1 - 1e-12)
        simData = meanslog + sdlog * norm.ppf(uniform)
    simData = np.exp(simData)
    simData -= offset

    # Set negative values to 0, when the original data has none
    if data_min >= 0:
        simData[simData < 0] = 0
    if not return_correlation:
        return simData, None
    # work out the correlation of matrix by columns, each column is a variable
    corrMatrix = np.atleast_2d(np.corrcoef(simData, rowvar=False))

    return simData, corrMatrix
