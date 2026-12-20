import numpy as np
import scipy.stats as scistats
from scipy.linalg import pinvh
from scipy.special import expit, fdtrc

"""
Regression tests used by the power analysis workers. The univariate functions test the association between an
outcome and each variable of a data matrix in turn (one model per variable), for all the variables at the same
time. multiple_linear_regression fits a single model with all the variables together.
"""

logistic_tests = ('lrt', 'wald')


def _check_inputs(x, outcome):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    outcome = np.asarray(outcome, dtype=float).ravel()
    if outcome.size != x.shape[0]:
        raise ValueError("outcome must have one value per sample (row of x)")
    return x, outcome


def _standardize(x):
    """Variables with mean 0 and standard deviation 1. Constant variables are set to 0."""
    centered = x - x.mean(axis=0)
    sd = centered.std(axis=0)
    # a variable which is constant apart from rounding error is treated as constant
    constant = sd <= 1e-12 * np.maximum(np.abs(x).max(axis=0), np.finfo(float).tiny)
    sd = np.where(constant, 1.0, sd)
    standardized = centered / sd
    standardized[:, constant] = 0.0
    return standardized, constant


def oneway_anova_pvalues(x, n_first):
    """
    P-value of a one-way ANOVA of 2 groups (the same as the t test of 2 groups with equal variances) for each
    variable of a data matrix. The same values as scipy.stats.f_oneway, calculated in a single pass over the
    data with sums and sums of squares, which is several times faster with thousands of variables.

    :param numpy.ndarray x: Data matrix (samples in rows, variables in columns). The first n_first rows are one
    group and the other rows are the other group.
    :param int n_first: Number of samples in the first group.
    :return: One p-value per variable. NaN for the variables without any variation.
    :rtype: numpy.ndarray
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n_samples = x.shape[0]
    n_second = n_samples - n_first
    if n_first < 1 or n_second < 1 or n_samples < 3:
        raise ValueError("A one-way ANOVA requires 2 groups with samples, and at least 3 samples")

    def sums_of_squares(values):
        sum_first = values[:n_first].sum(axis=0)
        sum_second = values[n_first:].sum(axis=0)
        total = np.einsum('ij,ij->j', values, values)
        group_ss = sum_first ** 2 / n_first + sum_second ** 2 / n_second
        return group_ss - (sum_first + sum_second) ** 2 / n_samples, total - group_ss, total

    between, within, total = sums_of_squares(x)
    # When the mean of a variable is very large compared with its variation, the sums of squares lose
    # precision: those variables are calculated again after centring them
    imprecise = np.flatnonzero(within < 1e-7 * total)
    if imprecise.size > 0:
        centered = x[:, imprecise] - x[:, imprecise].mean(axis=0)
        between[imprecise], within[imprecise], _ = sums_of_squares(centered)
        # a variable which is constant inside the groups, apart from rounding error
        scale = np.abs(x[:, imprecise]).max(axis=0)
        within[imprecise] = np.where(within[imprecise] <= n_samples * (1e-13 * scale) ** 2, 0.0,
                                     within[imprecise])
    with np.errstate(divide='ignore', invalid='ignore'):
        f_statistic = np.maximum(between, 0) / (within / (n_samples - 2))
        pvalues = fdtrc(1, n_samples - 2, f_statistic)
    # no variation at all: the test is not defined. (Without variation inside the groups only, it is 0.)
    pvalues[(within <= 0) & (between <= 0)] = np.nan
    return pvalues


def univariate_linear_pvalues(x, outcome):
    """
    P-value of a simple linear regression between a continuous outcome and each variable in turn: the test of
    the slope being 0. In a simple linear regression this is the same whether the variable or the outcome is
    the response, and the same as the test of their Pearson correlation.

    :param numpy.ndarray x: Data matrix (samples in rows, variables in columns).
    :param numpy.ndarray outcome: Continuous outcome, one value per sample.
    :return: One p-value per variable. Variables without any variation have a p-value of 1.
    :rtype: numpy.ndarray
    """
    x, outcome = _check_inputs(x, outcome)
    n_samples = outcome.size
    if n_samples < 3:
        raise ValueError("At least 3 samples are required for a linear regression")
    standardized, constant = _standardize(x)
    outcome_std, outcome_constant = _standardize(outcome.reshape(-1, 1))
    if outcome_constant[0]:
        raise ValueError("The outcome has no variation")

    correlation = np.clip(standardized.T @ outcome_std[:, 0] / n_samples, -1, 1)
    dof = n_samples - 2
    with np.errstate(divide='ignore'):
        t_statistic = correlation * np.sqrt(dof / (1 - correlation ** 2))
    pvalues = 2 * scistats.t.sf(np.abs(t_statistic), dof)
    pvalues[constant] = 1.0
    return pvalues


def univariate_logistic_pvalues(x, outcome, test='lrt', max_iter=50, tol=1e-9):
    """
    P-value of a logistic regression of a binary outcome on each variable in turn (an intercept and one
    variable per model): the test of the coefficient of the variable being 0. All the models are fitted at
    the same time, by Newton's method.

    :param numpy.ndarray x: Data matrix (samples in rows, variables in columns).
    :param numpy.ndarray outcome: Binary outcome (0 or 1), one value per sample.
    :param str test: 'lrt', for the likelihood ratio test (default), or 'wald', for the Wald test (the
    coefficient divided by its standard error, as in the summary table of most software). The two agree in
    large samples. When a variable separates the two groups perfectly, or almost, the Wald test loses power
    and can return p-values close to 1, while the likelihood ratio test stays valid.
    :param int max_iter: Maximum number of iterations.
    :param float tol: The iterations stop when the log-likelihood of every model changes by less than this.
    :return: One p-value per variable. Variables without any variation have a p-value of 1.
    :rtype: numpy.ndarray
    """
    if test not in logistic_tests:
        raise ValueError("test must be 'lrt' or 'wald'")
    x, outcome = _check_inputs(x, outcome)
    if not np.all((outcome == 0) | (outcome == 1)):
        raise ValueError("outcome must only have the values 0 and 1")
    n_samples, n_vars = x.shape
    proportion = outcome.mean()
    if proportion == 0 or proportion == 1:
        raise ValueError("outcome must have samples of the two groups")

    # The p-values do not depend on the location and scale of each variable
    standardized, constant = _standardize(x)
    y = outcome[:, None]

    def log_likelihood(intercept, slope):
        linear_predictor = intercept + standardized * slope
        return np.sum(y * linear_predictor - np.logaddexp(0, linear_predictor), axis=0), linear_predictor

    def gradient_and_hessian(linear_predictor):
        fitted = expit(linear_predictor)
        variance = fitted * (1 - fitted)
        residual = y - fitted
        weighted = variance * standardized
        return (residual.sum(axis=0), np.sum(standardized * residual, axis=0), variance.sum(axis=0),
                weighted.sum(axis=0), np.sum(weighted * standardized, axis=0))

    def solve(g0, g1, h00, h01, h11):
        # 2 by 2 system of each model. Without information (perfect separation) there is no step
        determinant = h00 * h11 - h01 ** 2
        usable = determinant > 1e-10 * h00 * h11
        determinant = np.where(usable, determinant, 1.0)
        return usable, determinant

    # Start from the model with only the intercept
    intercept = np.full(n_vars, np.log(proportion / (1 - proportion)))
    slope = np.zeros(n_vars)
    null_loglik = n_samples * (proportion * np.log(proportion) + (1 - proportion) * np.log(1 - proportion))
    loglik, linear_predictor = log_likelihood(intercept, slope)

    for _ in range(max_iter):
        g0, g1, h00, h01, h11 = gradient_and_hessian(linear_predictor)
        usable, determinant = solve(g0, g1, h00, h01, h11)
        step_intercept = np.where(usable, (h11 * g0 - h01 * g1) / determinant, 0.0)
        step_slope = np.where(usable, (h00 * g1 - h01 * g0) / determinant, 0.0)
        # limit the size of the step, for the models where the coefficient has no finite estimate
        largest = np.maximum(np.abs(step_intercept), np.abs(step_slope))
        shrink = np.where(largest > 5, 5 / np.maximum(largest, 5), 1.0)

        # halve the steps which do not improve the log-likelihood
        for _ in range(20):
            new_loglik, new_predictor = log_likelihood(intercept + shrink * step_intercept,
                                                       slope + shrink * step_slope)
            worse = new_loglik < loglik - 1e-12
            if not worse.any():
                break
            shrink = np.where(worse, shrink / 2, shrink)
        accepted = ~worse
        intercept = np.where(accepted, intercept + shrink * step_intercept, intercept)
        slope = np.where(accepted, slope + shrink * step_slope, slope)
        change = np.where(accepted, new_loglik - loglik, 0.0)
        loglik = np.where(accepted, new_loglik, loglik)
        linear_predictor = np.where(accepted, new_predictor, linear_predictor)
        if np.max(change) < tol:
            break

    if test == 'lrt':
        statistic = np.maximum(2 * (loglik - null_loglik), 0)
        pvalues = scistats.chi2.sf(statistic, 1)
    else:
        g0, g1, h00, h01, h11 = gradient_and_hessian(linear_predictor)
        usable, determinant = solve(g0, g1, h00, h01, h11)
        with np.errstate(divide='ignore', invalid='ignore'):
            standard_error = np.sqrt(h00 / determinant)
            pvalues = 2 * scistats.norm.sf(np.abs(slope / standard_error))
        # without information to estimate the standard error, the Wald test finds nothing
        pvalues = np.where(usable & np.isfinite(pvalues), pvalues, 1.0)

    pvalues[constant] = 1.0
    return pvalues


def multiple_linear_regression(x, outcome):
    """
    Linear regression of a continuous outcome on all the variables of a data matrix together (one model with
    an intercept and one coefficient per variable), by least squares.

    :param numpy.ndarray x: Data matrix (samples in rows, variables in columns) with the variables of the model.
    :param numpy.ndarray outcome: Continuous outcome, one value per sample.
    :return: Dictionary with 'pvalues' (test of each coefficient being 0, given all the other variables. It is
    1 for the variables without any variation), 'coefficients' (per standard deviation of each variable),
    'model_pvalue' (F test of all the coefficients being 0), 'r2' and 'dof' (residual degrees of freedom).
    :rtype: dict
    """
    x, outcome = _check_inputs(x, outcome)
    n_samples, n_vars = x.shape
    standardized, constant = _standardize(x)
    centered_outcome = outcome - outcome.mean()
    total_ss = np.sum(centered_outcome ** 2)
    if total_ss == 0:
        raise ValueError("The outcome has no variation")

    # Variables which are combinations of others are handled with the pseudo-inverse
    cross_product = standardized.T @ standardized
    inverse, rank = pinvh(cross_product, return_rank=True)
    rank = int(rank)
    dof = n_samples - 1 - rank
    if dof < 1:
        raise ValueError("Not enough samples for a model with {0} variables: {1} samples leave no degrees of "
                         "freedom for the residuals".format(n_vars, n_samples))

    coefficients = inverse @ (standardized.T @ centered_outcome)
    residual_ss = np.sum((centered_outcome - standardized @ coefficients) ** 2)
    residual_ss = max(residual_ss, 0.0)
    residual_variance = residual_ss / dof

    with np.errstate(divide='ignore', invalid='ignore'):
        standard_error = np.sqrt(np.clip(np.diag(inverse), 0, None) * residual_variance)
        t_statistic = coefficients / standard_error
        pvalues = 2 * scistats.t.sf(np.abs(t_statistic), dof)
        f_statistic = ((total_ss - residual_ss) / rank) / residual_variance if rank > 0 else 0.0
    pvalues = np.where(np.isfinite(pvalues), pvalues, 1.0)
    pvalues[constant] = 1.0
    model_pvalue = float(scistats.f.sf(f_statistic, rank, dof)) if rank > 0 else 1.0

    return {'pvalues': pvalues, 'coefficients': coefficients, 'model_pvalue': model_pvalue,
            'r2': 1 - residual_ss / total_ss, 'dof': dof}
