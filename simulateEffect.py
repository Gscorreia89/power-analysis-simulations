import numpy as np


def effect_cohen_d(x, effect_size, which_vars=0, which_samples=0, standardized=True, noise=0, weight=None):
    """

    Modify a data matrix adding an artificial effect parametrized by Cohen's d measure.
    The pooled standard deviation is calculated from the whole matrix, for the required variables.

    :param numpy.ndarray x: Data matrix
    :param numpy.ndarray or float effect_size: Value or vector of effect size to add
    :param numpy.ndarray, int or float which_vars: Index of variables to modify.
    :param numpy.ndarray or int which_samples: Index of samples to modify.
    :param boolean standardized: If True, use standardized effect size.
    :param float or numpy.ndarray noise: Noise value to add or noise covariance matrix.
    :param numpy.ndarray weight: Vector of values to weight the effect size (for example, pearson correlation).
    :return: Modified data matrix, with the added effect in the requested rows and columns
    and spiked in gaussian noise (optional).
    :rtype: numpy.ndarray
    """

    try:

        # if float, which_vars is interpreted as a proportion of variables, randomly selected
        if isinstance(which_vars, float):
            n_vars = which_samples * x.shape[1]
            which_vars = np.random.choice(x.shape[1], n_vars)

        # Use a standardized effect size
        if standardized is True:
            effect_size *= np.std(x[:, which_vars], axis=0)
        # Option to use weights  - ie, correlation weights
        if weight is not None:
            effect_size *= weight

        # Detect if noise is constant or a covariance matrix
        if isinstance(noise, np.ndarray):
            noise = np.dot(np.random.randn(np.array(which_samples).size, np.array(which_vars).size), noise)
        else:
            noise = np.random.randn(np.array(which_samples).size, np.array(which_vars).size) * noise
        # Add the effect and generate the output matrix
        x_modified = x
        x_modified[np.ix_(which_samples, which_vars)] = x_modified[np.ix_(which_samples, which_vars)] \
                                                        + effect_size + noise

        return x_modified

    except TypeError as terr:
        raise terr
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def effect_regression_model(x, effect_size_beta, effect_size_r2=None, intercept=0, which_vars=0, which_samples=0,
                            noise=0, standardized=True, weight=None):
    """

    Generate a set of artificial y variables to simulate a set of univariate linear regression analyses.
    Variables can be simulated using a provided set of desired regression coefficients and noise (epsilon) or a fixed
    r2 for each model (epsilon is automatically calculated).

    :param numpy.ndarray x: Data matrix
    :param numpy.ndarray or float: effect_size_beta: The regression coefficient effect size to use.
    :param numpy.ndarray or float effect_size_r2: The r2 desired for each model. When this argument is provided, the
    noise argument becomes redundant.
    :param numpy.ndarray or float intercept: Value or vector with the intercept to use in the model
    :param numpy.ndarray, int or float which_vars: Index of variables to use.
    :param numpy.ndarray or int which_samples: Index of samples to use.
    :param float or numpy.ndarray noise: Noise value to add or noise covariance matrix.
    :param boolean standardized: If True, use standardized regression coefficients.
    :param numpy.ndarray weight: Vector of values to weight the effect size (for example, pearson correlation).
    :return:
    :rtype: numpy.ndarray
    """

    try:

        # if float, which_vars is interpreted as a proportion of variables, randomly selected
        if type(which_vars) == float:
            n_vars = which_samples * x.shape[1]
            which_vars = np.random.choice(x.shape[1], n_vars)

        # Start adding effect using regression coefficients

        # Use standardized beta
        if standardized is True:
            effect_size_beta *= np.std(x[:, which_vars], axis=0)

        if weight is not None:
            effect_size_beta *= weight

        # Predicted y from the beta provided
        y_pred = x[np.ix_(which_samples, which_vars)] * effect_size_beta

        # generate fake y vector having the defined r2
        if effect_size_r2 is not None:
            # In this case the noise is adjusted so the desired r2 is achieved
            y_pred_var = np.sum(y_pred**2, axis=0)

            # Find the variance for a each r2
            rss = y_pred_var/effect_size_r2 - y_pred_var
            # Compare both approaches
            sigma_noise = np.sqrt(rss)
            sigma_noise = np.sqrt(np.sum((effect_size_beta*np.var(x[np.ix_(which_samples, which_vars)], axis=0))**2)
                                  * (1 - effect_size_r2) / effect_size_r2)
            noise = sigma_noise * np.random.randn(np.array(which_samples).size, np.array(which_vars).size)
        else:
            # Detect if noise is a constant or a covariance matrix
            if type(noise) == np.ndarray:
                noise = np.dot(np.random.randn(np.array(which_samples).size, np.array(which_vars).size), noise)
            # Option to use weights  - ie, correlation weights

        # Generate y_variable for each element in the matrix
        y_variables = intercept + y_pred + noise

        return y_variables

    except Exception as exp:
        raise exp


def effect_logistic_regression_model(x, effect_size_or, effect_size_r2=None, intercept=0, which_vars=0, which_samples=0,
                            noise=0, weight=None):
    """

    Generate a set of artificial y variables to simulate a set of univariate logistic regression analyses.
    Variables can be simulated using a provided set of desired regression coefficients and noise (epsilon) or a fixed
    r2 for each model (epsilon is automatically calculated).

    :param numpy.ndarray x: Data matrix
    :param numpy.ndarray or float: effect_size_beta: The regression coefficient effect size to use.
    :param numpy.ndarray or float effect_size_r2: The r2 desired for each model. When this argument is provided, the
    noise argument becomes redundant.
    :param numpy.ndarray or float intercept: Value or vector with the intercept to use in the model
    :param numpy.ndarray, int or float which_vars: Index of variables to use.
    :param numpy.ndarray or int which_samples: Index of samples to use.
    :param float or numpy.ndarray noise: Noise value to add or noise covariance matrix.
    :param numpy.ndarray weight: Vector of values to weight the effect size (for example, pearson correlation).
    :return:
    :rtype: numpy.ndarray
    """

    try:

        # if float, which_vars is interpreted as a proportion of variables, randomly selected
        if type(which_vars) == float:
            n_vars = which_samples * x.shape[1]
            which_vars = np.random.choice(x.shape[1], n_vars)

        # Start preparing the OR
        if weight is not None:
            effect_size_or *= weight

        # Predicted y from the beta provided
        y_pred = x[np.ix_(which_samples, which_vars)] * effect_size_or

        # generate fake y vector having the defined r2
        if effect_size_r2 is not None:
            # In this case the noise is adjusted so the desired r2 is achieved
            y_pred_var = np.sum(y_pred ** 2, axis=0)

            # Find the variance for a each r2
            rss = y_pred_var / effect_size_r2 - y_pred_var
            # Compare both approaches
            sigma_noise = np.sqrt(rss)
            sigma_noise = np.sqrt(np.sum((effect_size_or * np.var(x[np.ix_(which_samples, which_vars)], axis=0)) ** 2)
                                  * (1 - effect_size_r2) / effect_size_r2)
            noise = sigma_noise * np.random.randn(np.array(which_samples).size, np.array(which_vars).size)
        else:
            # Detect if noise is a constant or a covariance matrix
            if type(noise) == np.ndarray:
                noise = np.dot(np.random.randn(np.array(which_samples).size, np.array(which_vars).size), noise)
            # Option to use weights  - ie, correlation weights

        # Generate y_variable for each element in the matrix
        y_variables = intercept + y_pred + noise

        return y_variables

    except Exception as exp:
        raise exp


def effect_multivariate_regression_model(x, effect_size_beta, effect_size_r2=None, intercept=0,
                                         which_vars=0, which_samples=0, noise=0, standardized=True, weight=None):
    """

    Generate an artificial y variable to simulate a set of multivariate linear regression analysis.
    The simulated y variable is generated using the desired regression coefficients and noise (epsilon) or a fixed
    r2 value (epsilon is automatically calculated).

    :param numpy.ndarray x: Data matrix
    :param numpy.ndarray or float: effect_size_beta: The regression coefficient effect size to use.
    :param numpy.ndarray or float effect_size_r2: The r2 desired for each model. When this argument is provided, the
    noise argument becomes redundant.
    :param numpy.ndarray or float intercept: Value or vector with the intercept to use in the model
    :param numpy.ndarray, int or float which_vars: Index of variables to use.
    :param numpy.ndarray or int which_samples: Index of samples to use.
    :param float or numpy.ndarray noise: Noise value to add or noise covariance matrix.
    :param boolean standardized: If True, use standardized regression coefficients.
    :param numpy.ndarray weight: Vector of values to weight the effect size (for example, pearson correlation).
    :return:
    :rtype: numpy.ndarray
    """

    try:

        # if float, which_vars is interpreted as a proportion of variables, randomly selected
        if type(which_vars) == float:
            n_vars = which_samples * x.shape[1]
            which_vars = np.random.choice(x.shape[1], n_vars)

        # Start adding effect using regression coefficients

        # Use standardized beta
        if standardized is True:
            effect_size_beta *= np.std(x[:, which_vars], axis=0)

        if weight is not None:
            effect_size_beta *= weight

        # Predicted y from the beta provided
        y_pred = np.dot(x[np.ix_(which_samples, which_vars)], effect_size_beta)

        # generate fake y vector having the defined r2
        if effect_size_r2 is not None:
            # In this case the noise is adjusted so the desired r2 is achieved
            y_pred_var = np.sum(y_pred**2, axis=0)

            # Find the variance for a each r2
            rss = y_pred_var/effect_size_r2 - y_pred_var
            # Compare both approaches
            sigma_noise = np.sqrt(rss)
            sigma_noise = np.sqrt(np.sum((effect_size_beta*np.var(x[np.ix_(which_samples, which_vars)], axis=0))**2)
                                  * (1 - effect_size_r2) / effect_size_r2)
            noise = sigma_noise * np.random.randn(np.array(which_samples).size, np.array(which_vars).size)
        else:
            # Detect if noise is a constant or a covariance matrix
            if type(noise) == np.ndarray:
                noise = np.dot(np.random.randn(np.array(which_samples).size, np.array(which_vars).size), noise)
            # Option to use weights  - ie, correlation weights

        # Generate y_variable for each element in the matrix
        y_variables = intercept + y_pred + noise

        return y_variables

    except Exception as exp:
        raise exp


def effect_regression_mixed_model(x, fixed_effectsize, random_effectmatrix, which_vars=0, which_samples=0, mode='r2',
                                  noise=1, standardized=True):
    return x


def effect_pca_model(x, loadings, scores, mode='r2', noise=1):
    return None


def effect_pls_regression_model(x, weights, scores, mode='r2y', noise=1):
    return None


def effect_pls_da_model(x, weights, scores, mode='r2y', noise=1):
    return None


def effect_pls_canonical_model(x, x_weights, t_scores, y_weights, u_scores, mode='r2y', noise=1):
    return None


def effect_gaussian_noise(x, which_vars=0, which_samples=0, standardized=True):

    return None


def simulate_y(means, cov=None, noise=None):
    """

    :param means:
    :param cov:
    :param noise:
    :return:
    """

    if cov is None:
        cov = np.eye(means.size)
    if noise is None:
        noise = np.eye(means.size)

    y_matrix = np.dot(means + np.random.randn(), cov) + noise

    return y_matrix
