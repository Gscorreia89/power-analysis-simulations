import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm, rankdata, t as student_t
from sklearn.covariance import ledoit_wolf_shrinkage

"""
Copulas used by the simulation models to generate variables which are correlated with each other.

A copula generates, for each sample, one value between 0 and 1 per variable (its position in the distribution of
that variable). The simulation models then transform each of these values with the distribution of its variable.

Two copulas are available, both defined by a correlation matrix:
 - 'gaussian': the dependence between variables of a multivariate normal distribution.
 - 't': the dependence between variables of a multivariate Student t distribution. Compared with the Gaussian
   copula, extreme values of different variables occur together in the same sample more often (tail
   dependence). The smaller the degrees of freedom (df), the stronger this is. With a large df (more than
   about 30) it is practically the same as the Gaussian copula.
"""

copula_types = ('gaussian', 't')
# range for the estimation of the degrees of freedom of the t copula
_df_bounds = (2.0, 200.0)


covariance_types = ('Estimate', 'ShrinkageLedoitWolf', 'ShrinkageOAS', 'Diagonal')


def covariance_factor(samples, covtype):
    """

    Estimate the covariance between the variables of a data matrix, as a factor from which normal samples
    with that covariance are generated directly (see draw_from_factor). The covariance matrix, which is
    factor.T @ factor + diag(noise_sd ** 2), is never calculated or decomposed: with many variables this is
    much faster, and it is exactly the same distribution.

    :param numpy.ndarray samples: Data matrix (samples in rows, variables in columns).
    :param str covtype: 'Estimate' (sample covariance), 'ShrinkageLedoitWolf' or 'ShrinkageOAS' (the variances
    of the sample covariance, with its correlations shrunk towards no correlation: the Ledoit-Wolf or the OAS
    shrinkage coefficient, as in scikit-learn, of the variables scaled to unit variance) or 'Diagonal'
    (variance of each variable and no correlation). All of them have the same variance for each variable, the
    one calculated with the number of samples - 1. The OAS coefficient is the one of scikit-learn, which
    leaves out the terms in 2 / number of variables of the original article: with fewer than about 10
    variables it shrinks more than the article's formula.
    :return: factor (matrix with one column per variable, or None) and noise_sd (one value per variable).
    """
    if covtype not in covariance_types:
        raise ValueError('Unknown Covariance type')
    samples = np.asarray(samples, dtype=float)
    n_samples, n_vars = samples.shape
    centered = samples - samples.mean(axis=0)

    if covtype == 'Diagonal':
        # the diagonal of the 'Estimate' covariance
        return None, np.sqrt(np.sum(centered ** 2, axis=0) / max(n_samples - 1, 1))
    if covtype == 'Estimate':
        return centered / np.sqrt(max(n_samples - 1, 1)), np.zeros(n_vars)

    # Shrinkage of the correlation matrix towards no correlation, which keeps the variance of every variable.
    # (Shrinking the covariance matrix itself moves every variance towards the mean of all the variances:
    # when they differ by orders of magnitude, as in spectra, the variables with a low variance are swamped.)
    sd = np.sqrt(np.sum(centered ** 2, axis=0) / n_samples)
    varying = sd > 0
    standardized = np.zeros_like(centered)
    standardized[:, varying] = centered[:, varying] / sd[varying]
    shrinkage = 0.0
    if varying.sum() > 1:
        shrinkage = ledoit_wolf_shrinkage(standardized[:, varying]) if covtype == 'ShrinkageLedoitWolf' \
            else _oas_shrinkage(standardized[:, varying])
    # back to the scale of the data, with the same variances as 'Estimate'
    sample_sd = sd * np.sqrt(n_samples / max(n_samples - 1, 1))
    return (np.sqrt(1 - shrinkage) * standardized / np.sqrt(n_samples) * sample_sd,
            np.sqrt(shrinkage) * sample_sd)


def _oas_shrinkage(centered):
    """
    Oracle Approximating Shrinkage coefficient, the same value as sklearn.covariance.oas, computed without
    the variables by variables covariance matrix: the sum of its squared entries is taken from the smaller of
    the two cross-product matrices, which with few samples and many variables is samples by samples.
    """
    n_samples, n_vars = centered.shape
    gram = centered @ centered.T if n_samples <= n_vars else centered.T @ centered
    gram = gram / n_samples
    mean_variance = np.trace(gram) / n_vars
    mean_squared = np.sum(gram ** 2) / n_vars ** 2
    numerator = mean_squared + mean_variance ** 2
    denominator = (n_samples + 1.0) * (mean_squared - mean_variance ** 2 / n_vars)
    return 1.0 if denominator == 0 else min(numerator / denominator, 1.0)


def factor_variance(factor, noise_sd):
    """Variance of each variable, for a covariance defined as in covariance_factor."""
    variance = np.asarray(noise_sd, dtype=float) ** 2
    if factor is not None:
        variance = variance + np.sum(factor ** 2, axis=0)
    return variance


def factor_covariance(factor, noise_sd):
    """Complete covariance matrix, for a covariance defined as in covariance_factor."""
    covariance = np.diag(np.asarray(noise_sd, dtype=float) ** 2)
    if factor is not None:
        covariance = covariance + factor.T @ factor
    return covariance


def draw_from_factor(rng, factor, noise_sd, nsamples):
    """

    Samples from a multivariate normal with mean 0 and the covariance factor.T @ factor + diag(noise_sd ** 2).
    Each sample is a random combination of the rows of the factor, plus independent noise in each variable.

    :param numpy.random.Generator rng: Random number generator.
    :param numpy.ndarray factor: Matrix with one column per variable, or None.
    :param numpy.ndarray noise_sd: Standard deviation of the independent noise of each variable.
    :param int nsamples: Number of samples.
    :return: Matrix (nsamples, number of variables).
    :rtype: numpy.ndarray
    """
    noise_sd = np.asarray(noise_sd, dtype=float)
    draws = np.zeros((nsamples, noise_sd.size))
    if factor is not None:
        if factor.shape[0] > factor.shape[1]:
            # more rows than variables: a smaller factor with the same factor.T @ factor
            factor = np.linalg.qr(factor, mode='r')
        draws += rng.standard_normal((nsamples, factor.shape[0])) @ factor
    if np.any(noise_sd > 0):
        draws += rng.standard_normal((nsamples, noise_sd.size)) * noise_sd
    return draws


def check_copula(copula, df):
    """Validate the copula arguments."""
    if copula not in copula_types:
        raise ValueError("copula must be 'gaussian' or 't'")
    if df is not None:
        if copula != 't':
            raise ValueError("df is only used with the 't' copula")
        if not df > 0:
            raise ValueError("df must be greater than 0")


def copula_uniforms(correlation, nsamples, random_state=None, copula='gaussian', df=None, factor=None,
                    noise_sd=None):
    """

    Generate samples from a copula.

    :param numpy.ndarray correlation: Correlation matrix of the copula.
    :param int nsamples: Number of samples.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str copula: 'gaussian' or 't'.
    :param float df: Degrees of freedom of the t copula.
    :param numpy.ndarray factor: Factor of the correlation matrix, as in covariance_factor. If this or noise_sd
    are used, the samples are generated from them and correlation is not used (it can be None).
    :param numpy.ndarray noise_sd: See factor.
    :return: Matrix (nsamples, number of variables) of values between 0 and 1.
    :rtype: numpy.ndarray
    """
    check_copula(copula, df)
    rng = np.random.default_rng(random_state)
    if factor is not None or noise_sd is not None:
        if noise_sd is None:
            noise_sd = np.zeros(factor.shape[1])
        latent = draw_from_factor(rng, factor, noise_sd, nsamples)
    else:
        correlation = np.asarray(correlation, dtype=float)
        latent = rng.multivariate_normal(np.zeros(correlation.shape[0]), correlation, nsamples, method='eigh')
    if copula == 'gaussian':
        return norm.cdf(latent)
    if df is None:
        raise ValueError("The 't' copula requires the df argument")
    # multivariate t: every variable of a sample is divided by the same random scale
    scale = np.sqrt(rng.chisquare(df, size=(nsamples, 1)) / df)
    return student_t.cdf(latent / scale, df)


def rank_uniforms(data):
    """Position of each value in the distribution of its variable (between 0 and 1), calculated from ranks."""
    data = np.asarray(data, dtype=float)
    return rankdata(data, axis=0) / (data.shape[0] + 1)


def t_copula_pairwise_loglik(uniforms, correlation, df):
    """
    Sum, over all pairs of variables, of the log likelihood of a bivariate t copula
    (pairwise composite likelihood).
    """
    x = student_t.ppf(uniforms, df)
    n_vars = x.shape[1]
    marginal = np.log1p(x ** 2 / df)
    constant = gammaln((df + 2) / 2) + gammaln(df / 2) - 2 * gammaln((df + 1) / 2)
    loglik = 0.0
    for j in range(n_vars - 1):
        rho = np.clip(correlation[j, j + 1:], -0.99, 0.99)[None, :]
        xj, xk = x[:, [j]], x[:, j + 1:]
        quadratic = (xj ** 2 - 2 * rho * xj * xk + xk ** 2) / (df * (1 - rho ** 2))
        loglik += np.sum(constant - 0.5 * np.log(1 - rho ** 2) - (df + 2) / 2 * np.log1p(quadratic)
                         + (df + 1) / 2 * (marginal[:, [j]] + marginal[:, j + 1:]))
    return float(loglik)


def estimate_t_copula_df(uniforms, correlation):
    """

    Estimate the degrees of freedom of a t copula, with the correlation matrix fixed, by maximum pairwise
    composite likelihood (the likelihood of every pair of variables is used, which is stable even with more
    variables than samples).

    :param numpy.ndarray uniforms: Matrix (samples, variables) with the position of each value in the
    distribution of its variable (between 0 and 1), for example from rank_uniforms. The variables must be
    continuous (without tied values).
    :param numpy.ndarray correlation: Correlation matrix of the copula, for the same variables.
    :return: Degrees of freedom, between 2 and 200. A value at the upper limit means that the data do not
    show more tail dependence than a Gaussian copula.
    :rtype: float
    """
    uniforms = np.asarray(uniforms, dtype=float)
    if uniforms.ndim != 2 or uniforms.shape[1] < 2:
        raise ValueError("At least 2 variables are required to estimate the df of the t copula")
    fit = minimize_scalar(lambda log_df: -t_copula_pairwise_loglik(uniforms, correlation, np.exp(log_df)),
                          bounds=np.log(_df_bounds), method='bounded', options={'xatol': 1e-3})
    return float(np.exp(fit.x))


def estimate_t_copula_df_from_data(data, correlation):
    """

    Estimate the degrees of freedom of a t copula from a data matrix, with the correlation matrix fixed.
    Only the variables without tied values (for example, without several zeros) are used, because the
    position of a tied value in the distribution of its variable is not known.

    :param numpy.ndarray data: Data matrix (samples in rows, variables in columns).
    :param numpy.ndarray correlation: Correlation matrix of the copula, for all the variables in data.
    :return: Degrees of freedom. See estimate_t_copula_df.
    :rtype: float
    """
    data = np.asarray(data, dtype=float)
    continuous = np.flatnonzero([np.unique(data[:, j]).size == data.shape[0] for j in range(data.shape[1])])
    if continuous.size < 2:
        raise ValueError("The df of the t copula can only be estimated with at least 2 variables without tied "
                         "values. Provide the df argument")
    return estimate_t_copula_df(rank_uniforms(data[:, continuous]), correlation[np.ix_(continuous, continuous)])
