import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import norm
from sklearn.covariance import LedoitWolf, OAS

from power_analysis_simulations.simulation.copulas import check_copula, copula_uniforms, estimate_t_copula_df_from_data

"""
Simulation of zero-inflated data, using a Gaussian copula with zero-inflated marginal distributions.

Each variable is modelled as a mixture: it is exactly 0 with probability p0, and otherwise it follows a
distribution which is normal after a generalised log transform (glog). The dependence between variables is
modelled with a latent multivariate normal variable (one latent value per variable): a variable is 0 when its
latent value falls below a threshold, and otherwise its value increases with its latent value.
"""

# Grid of latent correlation values used in the maximum likelihood estimation
_rho_grid = np.linspace(-0.975, 0.975, 79)
# Nodes and weights for the numerical integration of the bivariate normal distribution
_gl_nodes, _gl_weights = np.polynomial.legendre.leggauss(24)
_eps = 1e-12
# With fewer pairs of variables to estimate than this, starting other processes takes longer than it saves
_min_pairs_for_processes = 20000


def _glog(x, lam):
    """Generalised log transform. Close to log(2x) when x**2 >> lam, and close to linear when x**2 << lam."""
    return np.log(x + np.sqrt(x ** 2 + lam))


def _inverse_glog(z, lam):
    return (np.exp(z) - lam * np.exp(-z)) / 2


def _fit_positive_part(x, min_samples=10):
    """
    Fit the distribution of the values of a variable which are greater than 0: glog(x, lam) ~ normal(mu, sigma).
    The lam parameter, which sets the shape, is estimated by maximum likelihood. With less than min_samples
    values, lam is set to 0, which is a log-normal distribution. Then mu and sigma are estimated by matching
    the mean and the variance of the values.

    :return: lam, mu and sigma
    """
    if x.size == 0:
        return 0.0, 0.0, 0.0
    if x.size < 2 or np.ptp(x) == 0:
        return 0.0, float(np.mean(np.log(2 * x))), 0.0

    lam = 0.0
    if x.size >= min_samples:
        def negative_loglik(log_lam):
            z = _glog(x, np.exp(log_lam))
            # Normal log likelihood of the transformed values, plus the Jacobian of the transform
            return 0.5 * x.size * np.log(z.var()) + 0.5 * np.log(x ** 2 + np.exp(log_lam)).sum()

        scale = np.log(np.mean(x ** 2))
        lower = scale - 25
        fit = minimize_scalar(negative_loglik, bounds=(lower, scale + 12), method='bounded')
        # At the lower bound, the transform is not distinguishable from the log transform
        lam = float(np.exp(fit.x)) if fit.x > lower + 1 else 0.0

    # With lam fixed, mu and sigma are chosen so that the mean and the variance of the distribution are the
    # same as the mean and the variance of the values. The maximum likelihood estimates are very sensitive to
    # the smallest values, and can give a variance several times larger than the variance of the data.
    mean, var = x.mean(), x.var()
    if lam > 0:
        exp_sigma2 = (-mean ** 2 + np.sqrt(mean ** 4 + 2 * lam * (mean ** 2 + var + lam / 2))) / lam
    else:
        exp_sigma2 = 1 + var / mean ** 2
    b = 2 * mean / np.sqrt(exp_sigma2)
    mu = float(np.log((b + np.sqrt(b ** 2 + 4 * lam)) / 2))
    sigma = float(np.sqrt(np.log(exp_sigma2)))

    # These formulas are for the complete distribution, which with lam > 0 also has values below 0. Only its
    # part above 0 is used, so when that changes the mean and the variance they are matched numerically
    if lam > 0 and sigma > 0 and _probability_below_zero(lam, mu, sigma) > 1e-6:
        target = np.array([mean, np.sqrt(var)])

        def mismatch(parameters):
            fitted_mean, fitted_var = _moments_above_zero(lam, parameters[0], np.exp(parameters[1]))
            return (np.array([fitted_mean, np.sqrt(max(fitted_var, 0.0))]) - target) / target

        fit = least_squares(mismatch, [mu, np.log(sigma)], xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if np.all(np.isfinite(fit.x)) and np.max(np.abs(fit.fun)) < 1e-6:
            mu, sigma = float(fit.x[0]), float(np.exp(fit.x[1]))
    return lam, mu, sigma


def _moments_above_zero(lam, mu, sigma):
    """
    Mean and variance of the values above 0 of X = (exp(Z) - lam * exp(-Z)) / 2, with Z ~ normal(mu, sigma).
    X is above 0 when Z is above log(lam) / 2, and E[exp(a * Z); Z > c] has a closed form:
    exp(a * mu + a^2 * sigma^2 / 2) * P(normal(mu + a * sigma^2, sigma) > c).
    """
    cut = 0.5 * np.log(lam)

    def partial_expectation(a):
        return np.exp(a * mu + 0.5 * (a * sigma) ** 2) * norm.sf((cut - mu - a * sigma ** 2) / sigma)

    probability = partial_expectation(0)
    first = 0.5 * (partial_expectation(1) - lam * partial_expectation(-1)) / probability
    second = 0.25 * (partial_expectation(2) - 2 * lam * probability
                     + lam ** 2 * partial_expectation(-2)) / probability
    return first, second - first ** 2


def _probability_below_zero(lam, mu, sigma):
    """Probability that the fitted distribution, which is not bounded, generates a value which is not above 0."""
    if lam <= 0 or sigma <= 0:
        return 0.0
    return float(norm.cdf((0.5 * np.log(lam) - mu) / sigma))


def _bivariate_normal_cdf(h, k, rho):
    """
    P(X < h, Y < k) for a standard bivariate normal with correlation rho (a vector of values).
    Calculated by numerical integration of Plackett's formula.
    """
    rho = np.atleast_1d(rho)
    # integration points between 0 and each value of rho
    r = 0.5 * rho[:, None] * (_gl_nodes[None, :] + 1)
    integrand = np.exp(-(h ** 2 - 2 * h * k * r + k ** 2) / (2 * (1 - r ** 2))) / np.sqrt(1 - r ** 2)
    integral = 0.5 * rho * (integrand * _gl_weights[None, :]).sum(axis=1)
    return np.clip(norm.cdf(h) * norm.cdf(k) + integral / (2 * np.pi), _eps, 1)


def _latent_correlation(z_j, z_k, zero_j, zero_k, threshold_j, threshold_k):
    """
    Maximum likelihood estimate of the correlation between the latent normal values of 2 variables, where the
    latent value of a zero is only known to be below the threshold of its variable.
    """
    rho = _rho_grid[:, None]
    s = np.sqrt(1 - rho ** 2)

    both = ~zero_j & ~zero_k
    a, b = z_j[both][None, :], z_k[both][None, :]
    loglik = (-np.log(s) - (a ** 2 - 2 * rho * a * b + b ** 2) / (2 * s ** 2)).sum(axis=1)

    # only one of the values is a zero
    only_k = ~zero_j & zero_k
    if only_k.any():
        loglik += norm.logcdf((threshold_k - rho * z_j[only_k][None, :]) / s).sum(axis=1)
    only_j = zero_j & ~zero_k
    if only_j.any():
        loglik += norm.logcdf((threshold_j - rho * z_k[only_j][None, :]) / s).sum(axis=1)

    # both values are zeros
    n_both_zero = np.sum(zero_j & zero_k)
    if n_both_zero > 0:
        loglik += n_both_zero * np.log(_bivariate_normal_cdf(threshold_j, threshold_k, _rho_grid))

    best = int(np.argmax(loglik))
    if best == 0 or best == _rho_grid.size - 1:
        return _rho_grid[best]
    # refine the maximum with a parabola through the 3 points around it
    l0, l1, l2 = loglik[best - 1:best + 2]
    curvature = l0 - 2 * l1 + l2
    shift = 0.5 * (l0 - l2) / curvature if curvature < 0 else 0.0
    return _rho_grid[best] + shift * (_rho_grid[1] - _rho_grid[0])


def _latent_correlations(pairs, scores, zeros, thresholds):
    """_latent_correlation of each pair of variables in a list."""
    return [_latent_correlation(scores[:, j], scores[:, k], zeros[:, j], zeros[:, k], thresholds[j],
                                thresholds[k]) for j, k in pairs]


def _pairwise_latent_correlations(pairs, scores, zeros, thresholds, n_jobs=1):
    """
    _latent_correlation of each pair of variables in a list, in several processes when there are many pairs.

    :return: List with the correlation of each pair, in the same order.
    """
    n_processes = effective_n_jobs(n_jobs) if len(pairs) >= _min_pairs_for_processes else 1
    if n_processes <= 1 or len(pairs) == 0:
        return _latent_correlations(pairs, scores, zeros, thresholds)
    n_chunks = 4 * n_processes
    chunks = [pairs[start::n_chunks] for start in range(n_chunks)]
    estimates = Parallel(n_jobs=n_processes)(
        delayed(_latent_correlations)(chunk, scores, zeros, thresholds) for chunk in chunks)
    # back to the order of the list: chunk c has the pairs c, c + n_chunks, c + 2 * n_chunks, ...
    ordered = [None] * len(pairs)
    for start, values in enumerate(estimates):
        ordered[start::n_chunks] = values
    return ordered


def _nearest_correlation_matrix(corr, min_eigenvalue=1e-8):
    """Make a symmetric matrix with unit diagonal positive definite, by clipping its eigenvalues."""
    corr = (corr + corr.T) / 2
    eigval, eigvec = np.linalg.eigh(corr)
    if eigval.min() < min_eigenvalue:
        corr = (eigvec * np.clip(eigval, min_eigenvalue, None)) @ eigvec.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def fitZeroInflated(data, covtype='Estimate', copula='gaussian', df=None, n_jobs=1):
    """

    Fit the zero-inflated model to a data matrix.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns), without negative values.
    :param str covtype: How to estimate the correlation between the latent variables. 'Estimate' is the pairwise
    maximum likelihood estimate. 'ShrinkageLedoitWolf' and 'ShrinkageOAS' shrink that estimate towards no
    correlation, by the amount calculated with the corresponding estimator. 'Diagonal' means no correlation
    between variables.
    :param str copula: 'gaussian' (default) or 't', where extreme values of different variables occur together
    more often. See copulas.py. The correlation is estimated in the same way with both.
    :param float df: Degrees of freedom of the 't' copula. By default, estimated from the variables without
    zeros.
    :param int n_jobs: Number of processes used to estimate the correlations, when there are many pairs of
    variables with zeros. -1 means all the CPUs. The result is the same with any number.
    :return: Dictionary with the fitted parameters. For each variable, 'zero_probability' is the probability of
    a zero, 'lam', 'mu' and 'sigma' describe the distribution of the values greater than 0 (see
    _fit_positive_part) and 'correlation' is the correlation matrix of the latent variables. 'copula' and 'df'
    are the type of copula and its degrees of freedom.
    :rtype: dict
    """
    check_copula(copula, df)
    if covtype not in ('Estimate', 'ShrinkageLedoitWolf', 'ShrinkageOAS', 'Diagonal'):
        raise ValueError('Unknown Covariance type')

    data = np.asarray(data, dtype=float)
    if np.any(data < 0) or not np.all(np.isfinite(data)):
        raise ValueError("The zero-inflated model requires finite data without negative values")

    n_samples, n_vars = data.shape
    zeros = data == 0
    zero_probability = zeros.mean(axis=0)
    lam, mu, sigma = np.zeros(n_vars), np.zeros(n_vars), np.zeros(n_vars)

    # Latent normal value for each observation. For the zeros, start with the expected value of a standard
    # normal below the threshold of the variable. This is only used for the shrinkage estimators.
    thresholds = norm.ppf(zero_probability)
    scores = np.zeros(data.shape)
    for j in range(n_vars):
        positive = data[~zeros[:, j], j]
        lam[j], mu[j], sigma[j] = _fit_positive_part(positive)
        if positive.size > 0 and sigma[j] > 0:
            below_zero = _probability_below_zero(lam[j], mu[j], sigma[j])
            cdf = norm.cdf((_glog(positive, lam[j]) - mu[j]) / sigma[j])
            cdf = (cdf - below_zero) / (1 - below_zero)
            cdf = zero_probability[j] + (1 - zero_probability[j]) * cdf
            scores[~zeros[:, j], j] = norm.ppf(np.clip(cdf, _eps, 1 - 1e-9))
        if 0 < zero_probability[j] < 1:
            scores[zeros[:, j], j] = -norm.pdf(thresholds[j]) / zero_probability[j]

    correlation = np.eye(n_vars)
    if covtype != 'Diagonal':
        # variables which are always 0, or with a single value when not 0, have no correlation to estimate
        usable = np.flatnonzero(scores.std(axis=0) > 0)
        with_zeros = zeros.any(axis=0)
        # without zeros in either variable, the maximum likelihood estimate is the usual correlation
        correlation[np.ix_(usable, usable)] = np.corrcoef(scores[:, usable], rowvar=False).reshape(usable.size,
                                                                                                  usable.size)
        # the other pairs, each estimated on its own: in several processes when there are many of them
        pairs = [(j, k) for a, j in enumerate(usable) for k in usable[a + 1:] if with_zeros[j] or with_zeros[k]]
        for (j, k), rho in zip(pairs, _pairwise_latent_correlations(pairs, scores, zeros, thresholds, n_jobs)):
            correlation[j, k] = correlation[k, j] = rho

        if covtype in ('ShrinkageLedoitWolf', 'ShrinkageOAS'):
            estimator = LedoitWolf() if covtype == 'ShrinkageLedoitWolf' else OAS()
            standardized = scores[:, usable] / scores[:, usable].std(axis=0)
            shrinkage = estimator.fit(standardized).shrinkage_
            correlation = (1 - shrinkage) * correlation + shrinkage * np.eye(n_vars)

        correlation = _nearest_correlation_matrix(correlation)

    if copula == 't' and df is None:
        df = estimate_t_copula_df_from_data(data, correlation)

    return {'zero_probability': zero_probability, 'lam': lam, 'mu': mu, 'sigma': sigma,
            'correlation': correlation, 'copula': copula, 'df': df}


def sampleZeroInflated(model, nsamples, random_state=None):
    """

    Simulate data from a zero-inflated model fitted with fitZeroInflated.

    :param dict model: Fitted model.
    :param int nsamples: Number of samples to simulate.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :return: Simulated data matrix.
    :rtype: numpy.ndarray
    """
    rng = np.random.default_rng(random_state)
    zero_probability = model['zero_probability']
    n_vars = zero_probability.size

    uniform = copula_uniforms(model['correlation'], nsamples, rng, model.get('copula', 'gaussian'),
                              model.get('df'))

    sim_data = np.zeros((nsamples, n_vars))
    for j in range(n_vars):
        p0 = zero_probability[j]
        if p0 >= 1:
            continue
        lam, mu, sigma = model['lam'][j], model['mu'][j], model['sigma'][j]
        positive = uniform[:, j] > p0
        # position of each value in the distribution of the values greater than 0
        quantile = (uniform[positive, j] - p0) / (1 - p0)
        below_zero = _probability_below_zero(lam, mu, sigma)
        quantile = np.clip(below_zero + (1 - below_zero) * quantile, _eps, 1 - 1e-9)
        values = _inverse_glog(mu + sigma * norm.ppf(quantile), lam)
        sim_data[positive, j] = np.maximum(values, np.finfo(float).tiny)

    return sim_data


def simulateZeroInflated(data, covtype, nsamples, random_state=None, copula='gaussian', df=None,
                         return_correlation=True, n_jobs=1):
    """

    Simulate a new dataset from a zero-inflated model fitted to an existing data matrix.
    Same interface as simulateLogNormal.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns), without negative values.
    :param str covtype: How to estimate the correlation between variables. See fitZeroInflated.
    :param int nsamples: Number of samples to simulate.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str copula: 'gaussian' or 't'. See fitZeroInflated.
    :param float df: Degrees of freedom of the 't' copula. See fitZeroInflated.
    :param bool return_correlation: If False, the correlation matrix of the simulated data is not calculated
    (it can be very large with many variables) and None is returned in its place.
    :param int n_jobs: Number of processes used to fit the model. See fitZeroInflated.
    :return: Simulated data matrix and its correlation matrix (between variables).
    :rtype: tuple(numpy.ndarray, numpy.ndarray)
    """
    model = fitZeroInflated(data, covtype, copula=copula, df=df, n_jobs=n_jobs)
    sim_data = sampleZeroInflated(model, nsamples, random_state)

    if not return_correlation:
        return sim_data, None

    # Variables which are always the same value have no correlation with the others
    with np.errstate(divide='ignore', invalid='ignore'):
        corr_matrix = np.atleast_2d(np.nan_to_num(np.corrcoef(sim_data, rowvar=False)))
    np.fill_diagonal(corr_matrix, 1.0)

    return sim_data, corr_matrix
