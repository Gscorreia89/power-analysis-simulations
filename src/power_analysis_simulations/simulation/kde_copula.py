import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from scipy.special import ndtr
from scipy.stats import norm, rankdata
from power_analysis_simulations.simulation.zero_inflated import _pairwise_latent_correlations
from power_analysis_simulations.simulation.copulas import (check_copula, copula_uniforms, covariance_factor, estimate_t_copula_df_from_data,
                     factor_covariance, factor_variance)

"""
Simulation of data with a Gaussian copula and non-parametric marginal distributions.

The distribution of each variable is a univariate kernel density estimate (KDE, with a Gaussian kernel) of its
values. The dependence between variables is modelled with a Gaussian copula: a latent multivariate normal
variable, with one latent value per variable, where the value of each variable increases with its latent value.
"""

# Positions (in bandwidth units, around each observation) where the distribution function of a KDE is calculated
_kernel_offsets = np.linspace(-4, 4, 17)
_eps = 1e-12


def _bandwidth(x, bw_method):
    """Bandwidth (standard deviation of the Gaussian kernel) for the KDE of a variable."""
    if x.size < 2 or np.ptp(x) == 0:
        if bw_method not in ('silverman', 'scott'):
            _bandwidth(np.array([0.0, 1.0]), bw_method)   # only to validate the argument
        return 0.0
    sd = x.std(ddof=1)
    if bw_method == 'silverman':
        # Silverman's rule of thumb, which is robust to long tails
        iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
        spread = min(sd, iqr) if iqr > 0 else sd
        return 0.9 * spread * x.size ** (-1 / 5)
    if bw_method == 'scott':
        return 1.06 * sd * x.size ** (-1 / 5)
    if isinstance(bw_method, (int, float)) and not isinstance(bw_method, bool) and bw_method > 0:
        # as in scipy.stats.gaussian_kde, a number multiplies the standard deviation of the variable
        return bw_method * sd
    raise ValueError("bw_method must be 'silverman', 'scott' or a number greater than 0")


def _kde_distribution(x, bandwidth, reflect):
    """
    Distribution function of the KDE of a variable, calculated on a grid of values which follows the data.

    :param numpy.ndarray x: Values of the variable.
    :param float bandwidth: Standard deviation of the Gaussian kernel.
    :param bool reflect: If True the density below 0 is reflected, so that the distribution has no values
    below 0 (boundary correction for variables which cannot be negative).
    :return: Grid of values and the distribution function at each of them.
    """
    if bandwidth <= 0:
        # a variable which is constant
        return np.array([x[0], x[0]]), np.array([0.0, 1.0])

    grid = (x[:, None] + bandwidth * _kernel_offsets[None, :]).ravel()
    if reflect:
        grid = np.append(np.abs(grid), 0.0)
    grid = np.unique(grid)

    cdf = np.zeros(grid.size)
    # a few observations at a time, to keep the memory use small
    for values in np.array_split(x, max(1, x.size * grid.size // 2000000)):
        cdf += ndtr((grid[None, :] - values[:, None]) / bandwidth).sum(axis=0)
        if reflect:
            cdf -= ndtr((-grid[None, :] - values[:, None]) / bandwidth).sum(axis=0)
    cdf /= x.size

    return grid, np.clip(cdf, 0, 1)


def _fit_marginals(data, bw_method, nonnegative, zero_inflated):
    """Bandwidth, probability of a zero, and grid and distribution function of the KDE of each variable."""
    fitted = []
    for j in range(data.shape[1]):
        x = data[:, j]
        bandwidth, zero_probability = 0.0, 0.0
        if zero_inflated:
            zero_probability = float(np.mean(x == 0))
            x = x[x != 0]
        if x.size == 0:
            # a variable which is always 0
            grid, cdf = np.zeros(2), np.array([0.0, 1.0])
        else:
            bandwidth = _bandwidth(x, bw_method)
            grid, cdf = _kde_distribution(x, bandwidth, nonnegative)
            if zero_probability > 0:
                # values up to the probability of a zero in the distribution function are 0, and
                # the remainder is the distribution of the other values
                grid = np.concatenate(([0.0, 0.0], grid))
                cdf = np.concatenate(([0.0, zero_probability], zero_probability + (1 - zero_probability) * cdf))
        fitted.append((bandwidth, zero_probability, grid, cdf))
    return fitted


def fitKDECopula(data, covtype='Estimate', bw_method='silverman', nonnegative=None, zero_inflated=None,
                 copula='gaussian', df=None, n_jobs=1, censored_zeros=True):
    """

    Fit a Gaussian copula with KDE marginal distributions to a data matrix.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns).
    :param str covtype: How to estimate the correlation between the latent variables, from the normal scores
    of the data (the ranks of each variable, transformed to a normal distribution). 'Estimate' is the sample
    correlation. 'ShrinkageLedoitWolf' and 'ShrinkageOAS' are shrinkage estimators. 'Diagonal' means no
    correlation between variables.
    :param str or float bw_method: Bandwidth of the KDE. 'silverman' or 'scott' for these rules of thumb, or a
    number, which is multiplied by the standard deviation of each variable.
    :param bool nonnegative: If True, no values below 0 are generated. By default, this is True if the data
    has no negative values.
    :param bool zero_inflated: A KDE spreads the values which are exactly 0 over a range of small values. If
    True, a variable with zeros is instead exactly 0 with the probability observed in the data, and the KDE is
    only used for its other values. Variables without zeros are not affected. By default, this is True if the
    data has no negative values. Only possible when nonnegative is True.
    :param str copula: 'gaussian' (default) or 't', where extreme values of different variables occur together
    more often. See copulas.py. The correlation is estimated in the same way with both.
    :param float df: Degrees of freedom of the 't' copula. By default, estimated from the variables without
    tied values.
    :param int n_jobs: Number of threads used to fit the distribution of the variables (and of processes to
    estimate the correlations of the variables with zeros, when there are many). -1 means all the CPUs. The
    result is the same with any number.
    :param bool censored_zeros: With zero_inflated, the zeros of a variable all have the same rank, and the
    correlation of the normal scores underestimates its dependence on the other variables (by about 0.05 with
    a third to half of zeros). If True (default), the correlations of the variables with zeros are estimated
    by maximum likelihood, with a zero as a latent value which is only known to be below a threshold (as in
    the zero-inflated model). Each pair of variables is estimated on its own and the complete correlation
    matrix is decomposed, which takes longer with thousands of variables: use False to skip it. Without
    variables with zeros it makes no difference.
    :return: Dictionary with the fitted model. For each variable, 'grid' and 'cdf' are its distribution
    function, 'bandwidth' the bandwidth of its KDE and 'zero_probability' the probability of a value which is
    exactly 0. 'correlation' is the correlation matrix of the latent variables, and 'factor' and 'noise_sd' the
    same correlation in the form used to generate the samples (see copulas.covariance_factor). 'copula' and 'df' are the type
    of copula and its degrees of freedom.
    :rtype: dict
    """
    check_copula(copula, df)
    if covtype not in ('Estimate', 'ShrinkageLedoitWolf', 'ShrinkageOAS', 'Diagonal'):
        raise ValueError('Unknown Covariance type')

    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or not np.all(np.isfinite(data)):
        raise ValueError("data must be a matrix of finite values, with at least 2 samples")
    if nonnegative is None:
        nonnegative = bool(np.min(data) >= 0)
    elif nonnegative and np.min(data) < 0:
        raise ValueError("nonnegative cannot be True when the data has negative values")

    if zero_inflated is None:
        zero_inflated = nonnegative
    elif zero_inflated and not nonnegative:
        raise ValueError("zero_inflated requires nonnegative to be True")

    n_samples, n_vars = data.shape
    # The distribution of each variable, for a few variables at a time in each thread (most of the time is
    # spent in numpy functions which run in parallel in threads)
    chunks = np.array_split(np.arange(n_vars), max(1, min(n_vars, 4 * effective_n_jobs(n_jobs))))
    fitted = Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(_fit_marginals)(data[:, chunk], bw_method, nonnegative, zero_inflated) for chunk in chunks)
    fitted = [marginal for chunk in fitted for marginal in chunk]
    bandwidth = np.array([marginal[0] for marginal in fitted])
    zero_probability = np.array([marginal[1] for marginal in fitted])
    grids = [marginal[2] for marginal in fitted]
    cdfs = [marginal[3] for marginal in fitted]

    # Correlation of the latent variables, as a factor to generate the samples from (see copulas.py).
    # Without correlation, each latent variable is only independent noise.
    factor, noise_sd = None, np.ones(n_vars)
    if covtype != 'Diagonal':
        # Normal scores. Tied values (for example, zeros) get the same score
        scores = norm.ppf(rankdata(data, axis=0) / (n_samples + 1))
        # constant variables have no correlation to estimate
        usable = np.flatnonzero(scores.std(axis=0) > 0)
        if usable.size > 1:
            standardized = scores[:, usable] - scores[:, usable].mean(axis=0)
            standardized /= standardized.std(axis=0)
            usable_factor, usable_noise = covariance_factor(standardized, covtype)
            # from covariance to correlation
            sd = np.sqrt(factor_variance(usable_factor, usable_noise))
            factor = np.zeros((n_samples, n_vars))
            factor[:, usable] = usable_factor / sd
            noise_sd[usable] = usable_noise / sd
    correlation = factor_covariance(factor, noise_sd)
    np.fill_diagonal(correlation, 1.0)

    censored = np.zeros(n_vars, dtype=bool)
    if factor is not None and zero_inflated and censored_zeros:
        censored[usable] = (zero_probability[usable] > 0) & (zero_probability[usable] < 1)
    if censored.any():
        # The zeros of a variable all have the same rank, which makes its correlations with the other
        # variables look weaker than they are. The correlations of these variables are estimated again, each
        # pair on its own, taking a zero as a latent value which is only known to be below a threshold (the
        # maximum likelihood estimate used by the zero-inflated model).
        zeros = data == 0
        thresholds = norm.ppf(np.clip(zero_probability, _eps, 1 - _eps))
        pairs = [(int(j), int(k)) for a, j in enumerate(usable) for k in usable[a + 1:]
                 if censored[j] or censored[k]]
        # with a shrinkage estimator, these correlations are shrunk by the same coefficient as the others
        shrinkage = float(noise_sd[usable[0]] ** 2)
        for (j, k), rho in zip(pairs, _pairwise_latent_correlations(pairs, scores, zeros, thresholds, n_jobs)):
            correlation[j, k] = correlation[k, j] = (1 - shrinkage) * rho

        # The matrix put together from separate estimates is made a valid correlation matrix, and then a
        # factor to generate the samples from
        eigenvalues, eigenvectors = np.linalg.eigh((correlation + correlation.T) / 2)
        factor = np.sqrt(np.clip(eigenvalues, 1e-8, None))[:, None] * eigenvectors.T
        factor /= np.sqrt(np.sum(factor ** 2, axis=0))
        noise_sd = np.zeros(n_vars)
        correlation = factor.T @ factor
        np.fill_diagonal(correlation, 1.0)

    if copula == 't' and df is None:
        df = estimate_t_copula_df_from_data(data, correlation)

    return {'grid': grids, 'cdf': cdfs, 'bandwidth': bandwidth, 'zero_probability': zero_probability,
            'correlation': correlation, 'factor': factor, 'noise_sd': noise_sd, 'copula': copula, 'df': df}


def sampleKDECopula(model, nsamples, random_state=None):
    """

    Simulate data from a model fitted with fitKDECopula.

    :param dict model: Fitted model.
    :param int nsamples: Number of samples to simulate.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :return: Simulated data matrix.
    :rtype: numpy.ndarray
    """
    rng = np.random.default_rng(random_state)
    n_vars = len(model['grid'])

    uniform = copula_uniforms(model['correlation'], nsamples, rng, model.get('copula', 'gaussian'),
                              model.get('df'), factor=model.get('factor'), noise_sd=model.get('noise_sd'))

    sim_data = np.zeros((nsamples, n_vars))
    for j in range(n_vars):
        # Inverse of the distribution function of the KDE, by interpolation
        sim_data[:, j] = np.interp(uniform[:, j], model['cdf'][j], model['grid'][j])

    return sim_data


def simulateKDECopula(data, covtype, nsamples, random_state=None, bw_method='silverman', nonnegative=None,
                      zero_inflated=None, copula='gaussian', df=None, return_correlation=True, n_jobs=1,
                      censored_zeros=True):
    """

    Simulate a new dataset from a Gaussian copula with KDE marginal distributions, fitted to an existing
    data matrix. Same interface as simulateLogNormal.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns).
    :param str covtype: How to estimate the correlation between variables. See fitKDECopula.
    :param int nsamples: Number of samples to simulate.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str or float bw_method: Bandwidth of the KDE. See fitKDECopula.
    :param bool nonnegative: If True, no values below 0 are generated. See fitKDECopula.
    :param bool zero_inflated: If True, variables with zeros keep their proportion of zeros. See fitKDECopula.
    :param str copula: 'gaussian' or 't'. See fitKDECopula.
    :param float df: Degrees of freedom of the 't' copula. See fitKDECopula.
    :param bool return_correlation: If False, the correlation matrix of the simulated data is not calculated
    (it can be very large with many variables) and None is returned in its place.
    :param int n_jobs: Number of threads or processes used to fit the model. See fitKDECopula.
    :param bool censored_zeros: How to estimate the correlations of the variables with zeros. See fitKDECopula.
    :return: Simulated data matrix and its correlation matrix (between variables).
    :rtype: tuple(numpy.ndarray, numpy.ndarray)
    """
    model = fitKDECopula(data, covtype, bw_method=bw_method, nonnegative=nonnegative,
                         zero_inflated=zero_inflated, copula=copula, df=df, n_jobs=n_jobs,
                         censored_zeros=censored_zeros)
    sim_data = sampleKDECopula(model, nsamples, random_state)

    if not return_correlation:
        return sim_data, None

    # Variables which are always the same value have no correlation with the others
    with np.errstate(divide='ignore', invalid='ignore'):
        corr_matrix = np.atleast_2d(np.nan_to_num(np.corrcoef(sim_data, rowvar=False)))
    np.fill_diagonal(corr_matrix, 1.0)

    return sim_data, corr_matrix
