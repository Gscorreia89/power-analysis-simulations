import numpy as np


def _random_proportion_of_vars(proportion, n_total_vars, rng=np.random):
    """Select at random, without repeats, the indices of a proportion of the variables."""
    if not 0 <= proportion <= 1:
        raise ValueError("A proportion of variables must be between 0 and 1")
    n_vars = int(round(proportion * n_total_vars))
    return np.sort(rng.choice(n_total_vars, n_vars, replace=False))


def effect_cohen_d(x, effect_size, which_vars=0, which_samples=0, standardized=True, noise=0, weight=None,
                   random_state=None):
    """

    Modify a data matrix adding an artificial effect parametrized by Cohen's d measure.
    The standard deviation is calculated from the whole matrix (before modification), for the required variables.

    :param numpy.ndarray x: Data matrix (floating point). It is modified in place.
    :param numpy.ndarray or float effect_size: Value or vector (one per modified variable) of effect size to add.
    :param numpy.ndarray, int or float which_vars: Variables to modify, as an index, a vector of indices or a
    Boolean mask with one entry per variable. A float is interpreted as the proportion of variables to modify,
    which are then selected at random.
    :param numpy.ndarray or int which_samples: Index of samples to modify.
    :param boolean standardized: If True, use standardized effect size.
    :param float or numpy.ndarray noise: Noise value to add or noise covariance matrix.
    :param numpy.ndarray weight: Vector of values to weight the effect size (for example, pearson correlation),
    with one entry per variable in x or one entry per modified variable.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :return: Modified data matrix, with the added effect in the requested rows and columns
    and spiked in gaussian noise (optional).
    :rtype: numpy.ndarray
    """

    rng = np.random.default_rng(random_state)
    n_total_vars = x.shape[1]

    # if float, which_vars is interpreted as a proportion of variables, randomly selected
    if isinstance(which_vars, (float, np.floating)):
        which_vars = _random_proportion_of_vars(which_vars, n_total_vars, rng)
    else:
        which_vars = np.atleast_1d(np.asarray(which_vars))
        if which_vars.dtype == bool:
            if which_vars.size != n_total_vars:
                raise ValueError("A Boolean which_vars must have one entry per variable")
            which_vars = np.flatnonzero(which_vars)

    which_samples = np.atleast_1d(np.asarray(which_samples))

    # Work on a new array, so that the effect_size passed by the caller is never modified
    effect = np.asarray(effect_size, dtype=float)

    # Use a standardized effect size
    if standardized is True:
        effect = effect * np.std(x[:, which_vars], axis=0)
    # Option to use weights  - ie, correlation weights
    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        if weight.ndim == 1 and weight.size == n_total_vars:
            weight = weight[which_vars]
        effect = effect * weight

    # Detect if noise is constant or a covariance matrix
    if isinstance(noise, np.ndarray):
        noise = np.dot(rng.standard_normal((which_samples.size, which_vars.size)), noise)
    else:
        noise = rng.standard_normal((which_samples.size, which_vars.size)) * noise
    # Add the effect and generate the output matrix
    x_modified = x
    x_modified[np.ix_(which_samples, which_vars)] = x_modified[np.ix_(which_samples, which_vars)] + effect + noise

    return x_modified


def effect_correlation(x, outcome, effect_size, which_vars=0, weight=None, scale=None):
    """

    Modify a data matrix adding a linear dependence on a continuous outcome, parametrized by the Pearson
    correlation between the outcome and each modified variable.

    The outcome, standardized, is added to each variable with a slope of r / sqrt(1 - r^2) standard deviations
    of the variable. When the outcome is independent of the variable before the modification, their correlation
    after it is r. The standard deviation is calculated from the whole matrix (before modification).

    :param numpy.ndarray x: Data matrix (floating point). It is modified in place.
    :param numpy.ndarray outcome: Continuous outcome, with one value per sample (row of x).
    :param numpy.ndarray or float effect_size: Value or vector (one per modified variable) of the correlation to
    add, between -1 and 1 (not included).
    :param numpy.ndarray or int which_vars: Variables to modify, as an index, a vector of indices or a Boolean
    mask with one entry per variable.
    :param numpy.ndarray weight: Vector of values to weight the slope (for example, pearson correlation), with
    one entry per variable in x or one entry per modified variable.
    :param numpy.ndarray scale: Standard deviation of each modified variable, to use in place of the one
    calculated from x (for example, the standard deviation in the population x was sampled from).
    :return: Modified data matrix.
    :rtype: numpy.ndarray
    """
    n_total_vars = x.shape[1]
    which_vars = np.atleast_1d(np.asarray(which_vars))
    if which_vars.dtype == bool:
        if which_vars.size != n_total_vars:
            raise ValueError("A Boolean which_vars must have one entry per variable")
        which_vars = np.flatnonzero(which_vars)

    outcome = np.asarray(outcome, dtype=float).ravel()
    if outcome.size != x.shape[0]:
        raise ValueError("outcome must have one value per sample (row of x)")
    outcome_sd = outcome.std()
    if outcome_sd == 0:
        raise ValueError("The outcome has no variation")
    outcome = (outcome - outcome.mean()) / outcome_sd

    correlation = np.asarray(effect_size, dtype=float)
    if np.any(np.abs(correlation) >= 1):
        raise ValueError("The correlation must be between -1 and 1")
    if scale is None:
        scale = np.std(x[:, which_vars], axis=0)
    slope = correlation / np.sqrt(1 - correlation ** 2) * np.asarray(scale, dtype=float)
    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        if weight.ndim == 1 and weight.size == n_total_vars:
            weight = weight[which_vars]
        slope = slope * weight

    x[:, which_vars] = x[:, which_vars] + np.outer(outcome, slope)
    return x


def outcome_multiple_regression(x, effect_size_r2, which_vars=0, weight=None, random_state=None):
    """

    Simulate a continuous outcome which depends linearly on several variables of a data matrix together, with a
    given proportion of its variance explained by them (R2). The data matrix is not modified.

    The outcome is sqrt(R2) * signal + sqrt(1 - R2) * noise, where the signal is the sum of the selected
    variables, each one standardized (the same standardized coefficient for all of them, or proportional to
    weight), and then itself standardized. The noise has a standard normal distribution.

    :param numpy.ndarray x: Data matrix (samples in rows, variables in columns).
    :param float effect_size_r2: Proportion of the variance of the outcome explained by the variables, between 0
    and 1 (1 not included).
    :param numpy.ndarray or int which_vars: Variables the outcome depends on, as an index, a vector of indices
    or a Boolean mask with one entry per variable.
    :param numpy.ndarray weight: Relative size of the standardized coefficient of each variable, with one entry
    per variable in x or one entry per selected variable. By default they are all the same.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :return: Outcome, with one value per sample.
    :rtype: numpy.ndarray
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_total_vars = x.shape
    which_vars = np.atleast_1d(np.asarray(which_vars))
    if which_vars.dtype == bool:
        if which_vars.size != n_total_vars:
            raise ValueError("A Boolean which_vars must have one entry per variable")
        which_vars = np.flatnonzero(which_vars)
    if not 0 <= effect_size_r2 < 1:
        raise ValueError("The R2 must be between 0 and 1 (1 not included)")

    noise = rng.standard_normal(n_samples)
    if effect_size_r2 == 0 or which_vars.size == 0:
        return noise

    selected = np.asarray(x[:, which_vars], dtype=float)
    sd = selected.std(axis=0)
    standardized = (selected - selected.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        if weight.ndim == 1 and weight.size == n_total_vars:
            weight = weight[which_vars]
        standardized = standardized * weight
    signal = standardized.sum(axis=1)
    signal_sd = signal.std()
    if signal_sd == 0:
        raise ValueError("The variables selected have no variation: the outcome cannot depend on them")
    signal = (signal - signal.mean()) / signal_sd

    return np.sqrt(effect_size_r2) * signal + np.sqrt(1 - effect_size_r2) * noise
