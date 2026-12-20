import numpy as np
import scipy.stats as scistats

from power_analysis_simulations.effects import effect_cohen_d, effect_correlation, outcome_multiple_regression
from power_analysis_simulations.regression import (oneway_anova_pvalues, univariate_linear_pvalues,
                                                   univariate_logistic_pvalues, logistic_tests,
                                                   multiple_linear_regression)
from power_analysis_simulations.scoring import (score_confusionmetrics, score_classification_metrics, score_metrics, adjust_pvalues,
                          multiple_testing_methods)

"""
Code templates for each type of simulation, containing data selection, effect size addition or outcome simulation, 
analysis with each specific model and scoring, for specific effect and sample size combinations.
"""

# Metrics of the workers which predict a continuous outcome
pls_regression_metrics = ['Model Significant', 'Q2', 'Correlation', 'RMSE']

_modification_types = ('correlation', 'specified', 'proportion', 'correlation_weighted')


def _check_arguments(data, variables, weight, modification_type, class_balance):
    """
    Validation of the arguments shared by the simulation workers.

    :return: The weight as a vector with one value per variable, or None.
    """
    if modification_type not in _modification_types:
        raise ValueError("modification_type argument not supported")
    is_proportion = isinstance(variables, (float, np.floating))
    if modification_type == 'proportion' and not is_proportion:
        raise TypeError("When using 'proportion' as modification_type 'variables' must be a float")
    if modification_type != 'proportion' and is_proportion:
        raise TypeError("A float 'variables' is only supported with 'proportion' as modification_type")
    if modification_type == 'correlation_weighted' and weight is None:
        raise ValueError("'correlation_weighted' as modification_type requires the weight argument")
    if not 0 < class_balance < 1:
        raise ValueError("class_balance must be between 0 and 1")

    if weight is not None:
        weight = np.asarray(weight, dtype=float)
        n_vars = data.shape[1]
        if weight.ndim == 2 and weight.shape[0] == n_vars:
            # One column per variable requested: for each variable, use the weight with the largest magnitude
            strongest = np.argmax(np.abs(weight), axis=1)
            weight = weight[np.arange(n_vars), strongest]
        if weight.shape != (n_vars,):
            raise ValueError("weight must have one entry (or one row) per variable")
    return weight


def _variables_to_modify(rng, n_vars, variables, weight, weight_threshold, modification_type):
    """Boolean mask of the variables which will be modified in one repeat of a simulation."""
    var_to_mod = np.zeros(n_vars, dtype=bool)
    if modification_type == 'proportion':
        n_to_mod = int(round(variables * n_vars))
        var_to_mod[rng.choice(n_vars, n_to_mod, replace=False)] = True
    else:
        var_to_mod[variables] = True
        # Also modify the variables above a certain threshold of correlation
        if weight is not None and modification_type in ('correlation', 'correlation_weighted'):
            var_to_mod |= np.abs(weight) >= weight_threshold
    return var_to_mod


def _group_sizes(n_samples, class_balance):
    """Number of samples in the group which receives the effect, out of n_samples."""
    n_modified = int(round(class_balance * n_samples))
    if n_modified < 1 or n_modified >= n_samples:
        raise ValueError("Sample size and class_balance leave one of the groups without samples")
    return n_modified


def _draw_samples(rng, data, n_samples):
    """Random subset of the rows of the data, without repeated rows."""
    if n_samples > data.shape[0]:
        raise ValueError("Not enough samples in data: {0} are required for the largest sample size, "
                         "but there are only {1}".format(n_samples, data.shape[0]))
    # indexing with a list of rows always makes a new array, which the workers can modify
    return np.asarray(data[rng.choice(data.shape[0], n_samples, replace=False), :], dtype=float)


def _cell_seeds(random_state, n_effect_sizes, n_sample_sizes):
    """
    One seed for each combination of effect size and sample size, so that the results of a combination are
    the same whether it is calculated alone or together with the others.
    """
    return np.random.default_rng(random_state).integers(0, 2 ** 63 - 1, size=(n_effect_sizes, n_sample_sizes))


class _PopulationScale:
    """
    Standard deviation of the variables in the data the samples are drawn from, and direction of the effect
    added to each of them.

    The effect sizes are standardized with the standard deviation of the whole data (the population), and not
    with the one of the samples drawn in each repeat: that one is an estimate which changes from repeat to
    repeat, and with few samples it makes the effect added smaller than the one requested and related to the
    variation found in the same samples by the test, which lowers the power.

    The standard deviations are calculated when they are first needed, and only for the variables modified.
    """

    def __init__(self, data, variables, weight, modification_type):
        self.data = data
        self.sd = np.full(data.shape[1], np.nan)
        # In the 'correlation' modification type, a variable with a negative correlation with the variables
        # requested changes in the opposite direction, as it does in the data. The variables requested always
        # change in the direction of the effect. ('correlation_weighted' already multiplies by the weight.)
        self.direction = np.ones(data.shape[1])
        if modification_type == 'correlation' and weight is not None:
            self.direction[np.asarray(weight) < 0] = -1.0
            self.direction[variables] = 1.0

    def __call__(self, var_to_mod):
        """Standard deviation, with the sign of the direction of the effect, of the variables in the mask."""
        missing = var_to_mod & np.isnan(self.sd)
        if missing.any():
            self.sd[missing] = np.std(self.data[:, missing], axis=0)
        return self.sd[var_to_mod] * self.direction[var_to_mod]


def _univariate_testing_simulation(data, variables, effect_size, sample_size, samples_per_unit, modify_and_test,
                                   alpha, n_repeats, weight, weight_threshold, modification_type,
                                   weighting_scheme, random_state, multiple_testing_correction, cells):
    """
    The part shared by the workers which test every variable in turn (ANOVA, linear and logistic regression):
    for each effect size, sample size and repeat, samples are drawn, the variables to modify are selected,
    modify_and_test adds the effect and returns one p-value per variable, and the p-values are scored against
    the variables which were modified.

    :param int samples_per_unit: Number of samples drawn for a sample size of 1 (2 with two groups).
    :param modify_and_test: Function called with (random generator, data drawn, mask of the variables to
    modify, effect size, number of samples). It modifies the data in place and returns the p-values.
    It can also return (p-values, expected hits, dictionary of other results to keep for each repeat), when
    only part of the variables are tested.
    :return: Dictionary of results. See anova_oneway_simulation.
    """
    if multiple_testing_correction is not None and multiple_testing_correction not in multiple_testing_methods:
        raise ValueError("Multiple testing correction method not supported")

    effect_size = np.atleast_1d(effect_size).ravel()
    sample_size = np.atleast_1d(sample_size).ravel()
    n_vars = data.shape[1]
    seeds = _cell_seeds(random_state, effect_size.size, sample_size.size)

    # get the list of metrics calculated in scoreResults and update
    shape = (effect_size.size, sample_size.size, n_repeats)
    results = {key: np.zeros(shape) for key in score_metrics}
    adjusted_results = {key: np.zeros(shape) for key in score_metrics}

    # Loop over effect size, sample size and finally each monte carlo repeat
    for eff_idx, curr_effect in enumerate(effect_size):
        for ssize_idx, curr_ssize in enumerate(sample_size):
            if cells is not None and (eff_idx, ssize_idx) not in cells:
                continue
            rng = np.random.default_rng(seeds[eff_idx, ssize_idx])
            n_total = samples_per_unit * int(curr_ssize)

            for rep_idx in range(n_repeats):

                # Select a subset of the simulated spectra
                mod_data = _draw_samples(rng, data, n_total)

                var_to_mod = _variables_to_modify(rng, n_vars, variables, weight, weight_threshold,
                                                  modification_type)
                # Every variable which is modified is expected to be found
                expected_hits = var_to_mod

                pvals = modify_and_test(rng, mod_data, var_to_mod, curr_effect, n_total)
                if isinstance(pvals, tuple):
                    # A worker which only tests part of the variables, and which has other results to keep
                    pvals, expected_hits, other_results = pvals
                    for key, value in other_results.items():
                        if key not in results:
                            results[key] = np.zeros(shape)
                        results[key][eff_idx, ssize_idx, rep_idx] = value

                corr_postmod = None
                if weighting_scheme is not None:
                    # recalculate the correlation between variables following the modification, to use in scoring
                    corr_postmod = np.corrcoef(mod_data, rowvar=False)[:, var_to_mod]
                    # variables without any variance have no defined correlation
                    corr_postmod = np.nan_to_num(corr_postmod)

                scored_res = score_confusionmetrics(result_vector=pvals, expected_hits=expected_hits,
                                                    weight_vector=corr_postmod, alpha=alpha,
                                                    weighting_scheme=weighting_scheme)
                for key in scored_res.keys():
                    results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]

                if multiple_testing_correction is not None:
                    scored_res = score_confusionmetrics(result_vector=adjust_pvalues(pvals,
                                                                                     multiple_testing_correction),
                                                        expected_hits=expected_hits, weight_vector=corr_postmod,
                                                        alpha=alpha, weighting_scheme=weighting_scheme)
                    for key in scored_res.keys():
                        adjusted_results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]

    results['Effect Size'] = effect_size
    results['Sample Size'] = sample_size
    if multiple_testing_correction is not None:
        adjusted_results['Effect Size'] = effect_size
        adjusted_results['Sample Size'] = sample_size
        adjusted_results['Method'] = multiple_testing_correction
        results['Adjusted'] = adjusted_results

    return results


def anova_oneway_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                            weight_threshold=0.8, modification_type='correlation', class_balance=0.5,
                            weighting_scheme=None, random_state=None, multiple_testing_correction=None, cells=None):
    """
    Worker function to perform power calculations for a one-way ANOVA model (2 groups), with effect size added
    parametrized using Cohen's d measure.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Which variables to modify. An int or a vector of ints are
    indices of the variables to modify (all together). A float (only with modification_type 'proportion') is the
    proportion of variables to modify, selected at random in each repeat.
    :param numpy.ndarray effect_size: Effect sizes (Cohen's d) to test: the change added to a variable, in
    standard deviations of that variable in data.
    :param numpy.ndarray sample_size: Sample sizes to test. Each is the number of samples per group when
    class_balance is 0.5, so that the total number of samples used is 2 * sample size.
    :param float alpha: Significance threshold.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: One value per variable (usually its pearson correlation with the variable
    being modified), or a matrix with one row per variable and one column per variable being modified. Used by
    the 'correlation' and 'correlation_weighted' modification types.
    :param float weight_threshold: Variables with an absolute weight >= this value are also modified, in the
    'correlation' and 'correlation_weighted' modification types.
    :param str modification_type: How to modify the data. 'specified' means only the variables requested are
    modified. 'correlation' also modifies every variable whose absolute weight is >= weight_threshold, by the
    same amount and in the direction of its weight (the opposite direction when the weight is negative).
    'correlation_weighted' does the same, but the effect added to each variable is multiplied by its weight.
    'proportion' modifies a random proportion of the variables.
    :param float class_balance: Proportion of the samples in the group which receives the effect.
    :param None, str or float weighting_scheme: Passed to the scoring function, together with the correlation
    between every variable and the modified variables, calculated after the modification.
    See scoring.score_confusionmetrics. The default is to score against the modified variables only.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str multiple_testing_correction: If 'bonferroni', 'fdr_bh' or 'fdr_by', the results are also
    scored after adjusting the p-values of all the variables for multiple testing with that method.
    :param cells: List of (position of the effect size, position of the sample size) with the combinations to
    calculate. The results of the others are left as 0. By default, all the combinations. Used by
    power_analysis to calculate the combinations in parallel.
    :return: Dictionary with one array per scoring metric, each of shape
    (number of effect sizes, number of sample sizes, n_repeats), and with the 'Effect Size' and 'Sample Size'
    tested. With multiple_testing_correction, 'Adjusted' is another dictionary like this one, with the
    results after the correction, and the 'Method' used.
    :rtype: dict
    """

    def modify_and_test(rng, mod_data, var_to_mod, curr_effect, n_total):
        # The first n_modified samples are the group which receives the effect
        n_modified = _group_sizes(n_total, class_balance)
        effect_cohen_d(mod_data, curr_effect * scale(var_to_mod), which_vars=var_to_mod,
                       which_samples=np.arange(n_modified), standardized=False, noise=0,
                       weight=weight if modification_type == 'correlation_weighted' else None, random_state=rng)
        # P-values for the one-way ANOVA
        return oneway_anova_pvalues(mod_data, n_modified)

    weight = _check_arguments(data, variables, weight, modification_type, class_balance)
    scale = _PopulationScale(data, variables, weight, modification_type)
    return _univariate_testing_simulation(data, variables, effect_size, sample_size, 2, modify_and_test, alpha,
                                          n_repeats, weight, weight_threshold, modification_type,
                                          weighting_scheme, random_state, multiple_testing_correction, cells)


def _import_plsda():
    try:
        from pyChemometrics import ChemometricsPLSDA
    except ImportError as error:
        raise ImportError("The PLS-DA simulation requires the pyChemometrics package (version 0.14 or later), "
                          "which is not installed") from error
    return ChemometricsPLSDA


def _select_n_components(plsda_class, model_arguments, x, y, max_components, rng):
    """
    Number of PLS components after which the cross-validated Q2Y stabilizes: the next component increases it by
    less than 5% of its value, or decreases it. If it is still increasing, max_components.
    """
    from sklearn.model_selection import StratifiedKFold

    n_splits = int(min(7, np.sum(y == 0), np.sum(y == 1)))
    # the same cross-validation splits for all the numbers of components
    cv_method = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(rng.integers(2 ** 31 - 1)))
    q2 = np.zeros(max_components)
    for ncomps in range(1, max_components + 1):
        model = plsda_class(ncomps=ncomps, **model_arguments)
        model.fit(x, y)
        model.cross_validation(x, y, cv_method=cv_method)
        q2[ncomps - 1] = model.cvParameters['PLS']['Q2Y']

    return _plateau(q2)


def plsda_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                     weight_threshold=0.8, modification_type='correlation', class_balance=0.5,
                     test_set_proportion=1, n_components=10, n_components_criteria='fixed', xscaler=None,
                     random_state=None, cells=None):
    """
    Worker function to perform power calculations for a PLS-DA model of 2 groups, with effect size added
    parametrized using Cohen's d measure. Requires the pyChemometrics package.

    In each repeat, a training set and an independent test set are drawn from the data, the same effect is
    added to one of the groups of both, a PLS-DA model is fitted to the training set and the classification
    of the samples of the test set is scored. The scores are therefore about samples and not about variables:
    the True Positive Rate is the proportion of the samples of the group with the effect which are classified
    correctly, and without any effect it is expected to be around 0.5.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Which variables to modify. See anova_oneway_simulation.
    :param numpy.ndarray effect_size: Effect sizes (Cohen's d) to test.
    :param numpy.ndarray sample_size: Sample sizes to test, for the training set. Each is the number of samples
    per group when class_balance is 0.5, so that the total number of samples in the training set is
    2 * sample size.
    :param float alpha: Not used. Only here so that all the workers can be called in the same way.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: See anova_oneway_simulation.
    :param float weight_threshold: See anova_oneway_simulation.
    :param str modification_type: See anova_oneway_simulation.
    :param float class_balance: Proportion of the samples in the group which receives the effect, in the
    training and in the test set.
    :param float test_set_proportion: Size of the test set, as a proportion of the size of the training set.
    :param int n_components: Number of PLS components, or the maximum number with the 'scree' criteria. It is
    reduced if the training set is too small for it.
    :param str n_components_criteria: 'fixed' to always use n_components. 'scree' to select the number of
    components in each repeat, by cross-validation of the training set: the number after which the Q2Y
    stabilizes (the next component increases it by less than 5%, or decreases it).
    :param xscaler: Scaler for the PLS-DA model. By default, the default of pyChemometrics.ChemometricsPLSDA
    (unit variance scaling).
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param cells: List of (position of the effect size, position of the sample size) with the combinations to
    calculate. The results of the others are left as 0. By default, all the combinations. Used by
    power_analysis to calculate the combinations in parallel.
    :return: Dictionary with one array per scoring metric and one with the 'Number of Components' used, each of
    shape (number of effect sizes, number of sample sizes, n_repeats), and with the 'Effect Size',
    'Sample Size' and 'Test Set Size' (total number of samples in the test set) tested.
    :rtype: dict
    """

    weight = _check_arguments(data, variables, weight, modification_type, class_balance)
    if n_components_criteria not in ('fixed', 'scree'):
        raise ValueError("n_components_criteria must be 'fixed' or 'scree'")
    if not test_set_proportion > 0:
        raise ValueError("test_set_proportion must be greater than 0")
    if int(n_components) < 1:
        raise ValueError("n_components must be at least 1")

    plsda_class = _import_plsda()
    model_arguments = {} if xscaler is None else {'xscaler': xscaler}
    scale = _PopulationScale(data, variables, weight, modification_type)

    effect_size = np.atleast_1d(effect_size).ravel()
    sample_size = np.atleast_1d(sample_size).ravel()
    n_vars = data.shape[1]
    seeds = _cell_seeds(random_state, effect_size.size, sample_size.size)

    shape = (effect_size.size, sample_size.size, n_repeats)
    results = {key: np.zeros(shape) for key in score_metrics}
    results['Number of Components'] = np.zeros(shape, dtype=int)
    test_set_size = np.array([int(round(test_set_proportion * 2 * int(size))) for size in sample_size])

    for eff_idx, curr_effect in enumerate(effect_size):
        for ssize_idx, curr_ssize in enumerate(sample_size):
            if cells is not None and (eff_idx, ssize_idx) not in cells:
                continue
            rng = np.random.default_rng(seeds[eff_idx, ssize_idx])
            n_train = 2 * int(curr_ssize)
            n_test = int(test_set_size[ssize_idx])
            # In both sets, the first samples are the group which receives the effect (class 1)
            n_train_modified = _group_sizes(n_train, class_balance)
            n_test_modified = _group_sizes(n_test, class_balance)

            train_y = np.zeros(n_train, dtype=int)
            train_y[:n_train_modified] = 1
            test_y = np.zeros(n_test, dtype=int)
            test_y[:n_test_modified] = 1

            # The model cannot have more components than the smallest training set of the cross-validation
            smallest_class = min(n_train_modified, n_train - n_train_modified)
            if n_components_criteria == 'scree' and smallest_class < 2:
                raise ValueError("The 'scree' criteria requires at least 2 samples per group")
            n_fit = n_train - int(np.ceil(n_train / min(7, smallest_class))) if n_components_criteria == 'scree' \
                else n_train
            max_components = int(max(1, min(n_components, n_vars, n_fit - 1)))

            for rep_idx in range(n_repeats):

                # Select different samples for the training and for the test set
                samples = _draw_samples(rng, data, n_train + n_test)
                train_x, test_x = samples[:n_train], samples[n_train:]

                var_to_mod = _variables_to_modify(rng, n_vars, variables, weight, weight_threshold,
                                                  modification_type)

                # The same change in the 2 sets: the effect size in standard deviations of the data
                shift = curr_effect * scale(var_to_mod)
                if modification_type == 'correlation_weighted':
                    shift = shift * weight[var_to_mod]
                train_x = effect_cohen_d(train_x, shift, which_vars=var_to_mod,
                                         which_samples=np.arange(n_train_modified), standardized=False,
                                         random_state=rng)
                test_x = effect_cohen_d(test_x, shift, which_vars=var_to_mod,
                                        which_samples=np.arange(n_test_modified), standardized=False,
                                        random_state=rng)

                curr_components = max_components
                if n_components_criteria == 'scree' and max_components > 1:
                    curr_components = _select_n_components(plsda_class, model_arguments, train_x, train_y,
                                                           max_components, rng)

                pls_da_model = plsda_class(ncomps=curr_components, **model_arguments)
                pls_da_model.fit(train_x, train_y)
                predicted_y = pls_da_model.predict(test_x)

                scored_res = score_classification_metrics(predicted_y, test_y, positive_class=1)
                for key in scored_res.keys():
                    results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]
                results['Number of Components'][eff_idx, ssize_idx, rep_idx] = curr_components

    results['Effect Size'] = effect_size
    results['Sample Size'] = sample_size
    results['Test Set Size'] = test_set_size

    return results


# Names of these workers in previous versions
_anova_oneway_simulation = anova_oneway_simulation


def _plateau(q2):
    """
    Number of components after which a cross-validated Q2 stabilizes: the next component increases it by less
    than 5% of its value, or decreases it. If it is still increasing, all the components.
    """
    q2 = np.asarray(q2, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        plateau = np.flatnonzero(np.diff(q2) / np.abs(q2[:-1]) < 0.05)
    return int(plateau[0]) + 1 if plateau.size > 0 else q2.size


def _import_pls():
    try:
        from pyChemometrics import ChemometricsPLS
    except ImportError as error:
        raise ImportError("The PLS regression simulation requires the pyChemometrics package (version 0.14 or "
                          "later), which is not installed") from error
    return ChemometricsPLS


def _select_pls_regression_components(pls_class, model_arguments, x, y, max_components, rng):
    """Number of components of a PLS regression after which the cross-validated Q2Y stabilizes (see _plateau)."""
    from sklearn.model_selection import KFold

    # the same cross-validation splits for all the numbers of components
    cv_method = KFold(n_splits=int(min(7, y.size)), shuffle=True, random_state=int(rng.integers(2 ** 31 - 1)))
    q2 = np.zeros(max_components)
    for ncomps in range(1, max_components + 1):
        model = pls_class(ncomps=ncomps, **model_arguments)
        model.fit(x, y)
        model.cross_validation(x, y, cv_method=cv_method)
        q2[ncomps - 1] = model.cvParameters['Q2Y']
    return _plateau(q2)


def pls_regression_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                              weight_threshold=0.8, modification_type='specified', test_set_proportion=1,
                              n_components=10, n_components_criteria='fixed', xscaler=None, yscaler=None,
                              random_state=None, cells=None, class_balance=0.5):
    """
    Worker function to perform power calculations for a PLS regression model of a continuous outcome.
    Requires the pyChemometrics package.

    In each repeat, a training set and an independent test set are drawn from the data, and an outcome is
    simulated for both which depends on some of the variables (see effects.outcome_multiple_regression; the
    data are not modified). A PLS regression model (pyChemometrics.ChemometricsPLS) is fitted to the training set and used to
    predict the outcome of the test set. The predictions are scored against the simulated outcome.

    The model is counted as significant in a repeat when, in the test set, the predicted and the simulated
    outcome have a positive correlation with a p-value (one-sided) below alpha. As the test set is not used
    to fit the model, this is a valid test of the model predicting anything at all, and without any effect it
    is significant in a proportion alpha of the repeats.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Variables the outcome depends on. An int or a vector of
    ints are indices of variables. A float (only with modification_type 'proportion') is the proportion of
    the variables, selected at random in each repeat.
    :param numpy.ndarray effect_size: Effect sizes to test: the proportion of the variance of the outcome
    explained by the variables it depends on (R2, from 0 to 1, 1 not included). This is the largest Q2 a model
    can reach.
    :param numpy.ndarray sample_size: Sample sizes to test, for the training set. As there are no groups, each
    is the total number of samples in the training set.
    :param float alpha: Significance threshold for the test of the predictions.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: One value per variable (usually its pearson correlation with the variables
    requested). Used by the 'correlation' and 'correlation_weighted' modification types.
    :param float weight_threshold: Threshold of the absolute weight, in the 'correlation' and
    'correlation_weighted' modification types.
    :param str modification_type: Which variables the outcome depends on. 'specified' (default) means only the
    variables requested. With 'correlation', also every variable whose absolute weight is >= weight_threshold,
    with the sign of its weight. 'correlation_weighted' is the same, with the coefficient of each variable
    proportional to its weight. 'proportion' is a random proportion of the variables.
    :param float test_set_proportion: Size of the test set, as a proportion of the size of the training set.
    It must have at least 3 samples.
    :param int n_components: Number of PLS components, or the maximum number with the 'scree' criteria. It is
    reduced if the training set is too small for it.
    :param str n_components_criteria: 'fixed' to always use n_components. 'scree' to select the number of
    components in each repeat, by cross-validation of the training set: the number after which the Q2
    stabilizes (the next component increases it by less than 5%, or decreases it).
    :param xscaler: Scaler of the variables in the model. By default, the default of
    pyChemometrics.ChemometricsPLS (unit variance scaling).
    :param yscaler: Scaler of the outcome in the model. By default, the default of
    pyChemometrics.ChemometricsPLS (mean centring).
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param cells: See anova_oneway_simulation.
    :param float class_balance: Not used. Only here so that all the workers can be called in the same way.
    :return: Dictionary with arrays of shape (number of effect sizes, number of sample sizes, n_repeats):
    'Model Significant' (1 when the predictions of the test set are significant, so that its mean is the power),
    'Q2' (1 - squared prediction error of the test set / its squared deviations from the mean of the training
    set), 'Correlation' (between the predicted and the simulated outcome of the test set), 'RMSE' (root mean
    squared prediction error of the test set; the outcome has a variance of 1) and 'Number of Components'. And
    with the 'Effect Size', 'Sample Size' and 'Test Set Size' tested.
    :rtype: dict
    """
    if n_components_criteria not in ('fixed', 'scree'):
        raise ValueError("n_components_criteria must be 'fixed' or 'scree'")
    if not test_set_proportion > 0:
        raise ValueError("test_set_proportion must be greater than 0")
    if int(n_components) < 1:
        raise ValueError("n_components must be at least 1")
    effect_size = np.atleast_1d(effect_size).ravel()
    sample_size = np.atleast_1d(sample_size).ravel()
    if np.any(effect_size < 0) or np.any(effect_size >= 1):
        raise ValueError("For a PLS regression the effect size is an R2: it must be between 0 and 1 "
                         "(1 not included)")
    test_set_size = np.array([int(round(test_set_proportion * int(size))) for size in sample_size])
    if np.any(sample_size < 4) or np.any(test_set_size < 3):
        raise ValueError("A PLS regression requires at least 4 samples in the training set and 3 in the test set")

    pls_class = _import_pls()
    model_arguments = {}
    if xscaler is not None:
        model_arguments['xscaler'] = xscaler
    if yscaler is not None:
        model_arguments['yscaler'] = yscaler

    weight = _check_arguments(data, variables, weight, modification_type, 0.5)
    n_vars = data.shape[1]
    direction = np.ones(n_vars)
    if modification_type == 'correlation' and weight is not None:
        direction[weight < 0] = -1.0
        direction[variables] = 1.0
    seeds = _cell_seeds(random_state, effect_size.size, sample_size.size)

    shape = (effect_size.size, sample_size.size, n_repeats)
    results = {key: np.zeros(shape) for key in pls_regression_metrics}
    results['Number of Components'] = np.zeros(shape, dtype=int)

    for eff_idx, curr_effect in enumerate(effect_size):
        for ssize_idx, curr_ssize in enumerate(sample_size):
            if cells is not None and (eff_idx, ssize_idx) not in cells:
                continue
            rng = np.random.default_rng(seeds[eff_idx, ssize_idx])
            n_train = int(curr_ssize)
            n_test = int(test_set_size[ssize_idx])
            # The model cannot have more components than the smallest training set of the cross-validation
            n_fit = n_train - int(np.ceil(n_train / min(7, n_train))) if n_components_criteria == 'scree' \
                else n_train
            max_components = int(max(1, min(n_components, n_vars, n_fit - 1)))

            for rep_idx in range(n_repeats):

                # Different samples for the training and for the test set, with an outcome from the same model
                samples = _draw_samples(rng, data, n_train + n_test)
                var_to_mod = _variables_to_modify(rng, n_vars, variables, weight, weight_threshold,
                                                  modification_type)
                outcome = outcome_multiple_regression(samples, curr_effect, which_vars=var_to_mod,
                                                      weight=weight if modification_type == 'correlation_weighted'
                                                      else direction, random_state=rng)
                train_x, test_x = samples[:n_train], samples[n_train:]
                train_y, test_y = outcome[:n_train], outcome[n_train:]

                curr_components = max_components
                if n_components_criteria == 'scree' and max_components > 1:
                    curr_components = _select_pls_regression_components(pls_class, model_arguments, train_x,
                                                                        train_y, max_components, rng)
                model = pls_class(ncomps=curr_components, **model_arguments)
                model.fit(train_x, train_y)
                predicted_y = np.ravel(model.predict(test_x))

                error_ss = np.sum((test_y - predicted_y) ** 2)
                correlation, pvalue = 0.0, 1.0
                if np.ptp(predicted_y) > 0 and np.ptp(test_y) > 0:
                    correlation = float(np.clip(np.corrcoef(predicted_y, test_y)[0, 1], -1, 1))
                    dof = n_test - 2
                    with np.errstate(divide='ignore'):
                        pvalue = scistats.t.sf(correlation * np.sqrt(dof / (1 - correlation ** 2)), dof)

                results['Model Significant'][eff_idx, ssize_idx, rep_idx] = float(pvalue < alpha)
                results['Q2'][eff_idx, ssize_idx, rep_idx] = 1 - error_ss / np.sum((test_y - train_y.mean()) ** 2)
                results['Correlation'][eff_idx, ssize_idx, rep_idx] = correlation
                results['RMSE'][eff_idx, ssize_idx, rep_idx] = np.sqrt(error_ss / n_test)
                results['Number of Components'][eff_idx, ssize_idx, rep_idx] = curr_components

    results['Effect Size'] = effect_size
    results['Sample Size'] = sample_size
    results['Test Set Size'] = test_set_size

    return results


def linear_regression_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                                 weight_threshold=0.8, modification_type='correlation', weighting_scheme=None,
                                 random_state=None, multiple_testing_correction=None, cells=None,
                                 class_balance=0.5):
    """
    Worker function to perform power calculations for a linear regression with a continuous outcome, one
    variable at a time.

    In each repeat, samples are drawn from the data, a continuous outcome (normal distribution) is simulated
    for them, and a linear dependence on the outcome is added to the variables to modify. Every variable is
    then tested against the outcome with a simple linear regression (see
    regression.univariate_linear_pvalues) and the p-values are scored like those of the ANOVA.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Which variables to modify. See anova_oneway_simulation.
    :param numpy.ndarray effect_size: Effect sizes to test: the Pearson correlation between the outcome and
    each modified variable (between -1 and 1, not included), which is also the standardized regression
    coefficient. Its square is the proportion of the variance explained (R2).
    :param numpy.ndarray sample_size: Sample sizes to test. As there are no groups, each is the total number
    of samples (and not the number per group, as in the workers for 2 groups).
    :param float alpha: Significance threshold.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: See anova_oneway_simulation.
    :param float weight_threshold: See anova_oneway_simulation.
    :param str modification_type: See anova_oneway_simulation. With 'correlation_weighted' the slope added to
    each variable is multiplied by its weight.
    :param None, str or float weighting_scheme: See anova_oneway_simulation.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str multiple_testing_correction: See anova_oneway_simulation.
    :param cells: See anova_oneway_simulation.
    :param float class_balance: Not used. Only here so that all the workers can be called in the same way.
    :return: Dictionary of results, with the same contents as the one of anova_oneway_simulation.
    :rtype: dict
    """
    if np.any(np.abs(np.atleast_1d(effect_size)) >= 1):
        raise ValueError("For a linear regression the effect size is a correlation: it must be between -1 and 1")
    if np.any(np.atleast_1d(sample_size) < 3):
        raise ValueError("A linear regression requires a sample size of at least 3")

    def modify_and_test(rng, mod_data, var_to_mod, curr_effect, n_total):
        outcome = rng.standard_normal(n_total)
        effect_correlation(mod_data, outcome, curr_effect, which_vars=var_to_mod,
                           weight=weight if modification_type == 'correlation_weighted' else None,
                           scale=scale(var_to_mod))
        return univariate_linear_pvalues(mod_data, outcome)

    weight = _check_arguments(data, variables, weight, modification_type, 0.5)
    scale = _PopulationScale(data, variables, weight, modification_type)
    return _univariate_testing_simulation(data, variables, effect_size, sample_size, 1, modify_and_test, alpha,
                                          n_repeats, weight, weight_threshold, modification_type,
                                          weighting_scheme, random_state, multiple_testing_correction, cells)


def logistic_regression_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                                   weight_threshold=0.8, modification_type='correlation', class_balance=0.5,
                                   weighting_scheme=None, random_state=None, multiple_testing_correction=None,
                                   cells=None, effect_size_type='cohen_d', test='lrt'):
    """
    Worker function to perform power calculations for a logistic regression with a binary outcome (2 groups),
    one variable at a time.

    The data are simulated exactly as in anova_oneway_simulation: samples are drawn and split in 2 groups, and
    the effect is added to the variables to modify in one of them. Then, for every variable, a logistic
    regression of the group on the variable is fitted and the coefficient of the variable is tested
    (see regression.univariate_logistic_pvalues).

    When a variable has a normal distribution with the same standard deviation in the 2 groups, a difference
    between the means of d standard deviations (Cohen's d) is exactly a logistic model with an odds ratio of
    exp(d) per standard deviation of the variable (the standard deviation inside each group). The effect size
    can therefore be given in either way.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Which variables to modify. See anova_oneway_simulation.
    :param numpy.ndarray effect_size: Effect sizes to test. See effect_size_type.
    :param numpy.ndarray sample_size: Sample sizes to test. Each is the number of samples per group when
    class_balance is 0.5, so that the total number of samples used is 2 * sample size.
    :param float alpha: Significance threshold.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: See anova_oneway_simulation.
    :param float weight_threshold: See anova_oneway_simulation.
    :param str modification_type: See anova_oneway_simulation.
    :param float class_balance: Proportion of the samples in the group which receives the effect (the cases).
    :param None, str or float weighting_scheme: See anova_oneway_simulation.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str multiple_testing_correction: See anova_oneway_simulation.
    :param cells: See anova_oneway_simulation.
    :param str effect_size_type: 'cohen_d' (default), when the effect sizes are differences between the means
    of the groups in standard deviations, or 'odds_ratio', when they are odds ratios per standard deviation of
    the variable (greater than 0; 1 is no effect).
    :param str test: 'lrt' (likelihood ratio test, default) or 'wald'.
    :return: Dictionary of results, with the same contents as the one of anova_oneway_simulation. The
    'Effect Size' is as provided, in the units of effect_size_type.
    :rtype: dict
    """
    if effect_size_type not in ('cohen_d', 'odds_ratio'):
        raise ValueError("effect_size_type must be 'cohen_d' or 'odds_ratio'")
    if test not in logistic_tests:
        raise ValueError("test must be 'lrt' or 'wald'")
    if effect_size_type == 'odds_ratio' and np.any(np.atleast_1d(effect_size) <= 0):
        raise ValueError("An odds ratio must be greater than 0")

    def modify_and_test(rng, mod_data, var_to_mod, curr_effect, n_total):
        # The first n_modified samples are the group which receives the effect
        n_modified = _group_sizes(n_total, class_balance)
        shift = np.log(curr_effect) if effect_size_type == 'odds_ratio' else curr_effect
        effect_cohen_d(mod_data, shift * scale(var_to_mod), which_vars=var_to_mod,
                       which_samples=np.arange(n_modified), standardized=False, noise=0,
                       weight=weight if modification_type == 'correlation_weighted' else None, random_state=rng)
        outcome = np.zeros(n_total)
        outcome[:n_modified] = 1
        return univariate_logistic_pvalues(mod_data, outcome, test=test)

    weight = _check_arguments(data, variables, weight, modification_type, class_balance)
    scale = _PopulationScale(data, variables, weight, modification_type)
    return _univariate_testing_simulation(data, variables, effect_size, sample_size, 2, modify_and_test, alpha,
                                          n_repeats, weight, weight_threshold, modification_type,
                                          weighting_scheme, random_state, multiple_testing_correction, cells)


def linear_regression_multivariate_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15,
                                              weight=None, weight_threshold=0.8, modification_type='specified',
                                              predictors=None, random_state=None,
                                              multiple_testing_correction=None, cells=None, class_balance=0.5):
    """
    Worker function to perform power calculations for a linear regression of a continuous outcome on several
    variables together, in a single model (multiple regression).

    In each repeat, samples are drawn from the data and an outcome is simulated which depends on some of the
    variables (see effects.outcome_multiple_regression). The data are not modified. The outcome is then
    regressed on all the predictors of the model together (see regression.multiple_linear_regression).
    The test of each coefficient is scored like the tests of the other workers: a true positive is a variable
    the outcome depends on which has a significant coefficient, and a false positive is another predictor of
    the model with a significant coefficient. The test of the whole model is also kept.

    Unlike in the regression of one variable at a time, each coefficient is tested given all the other
    predictors. A predictor which is only correlated with a variable the outcome depends on is therefore not
    expected to be found, and the power to find the variables with an effect decreases with the correlation
    between predictors.

    :param numpy.ndarray data: Data matrix to sample from (samples in rows, variables in columns).
    :param int, float or numpy.ndarray variables: Variables the outcome depends on. An int or a vector of
    ints are indices of variables (in data). A float (only with modification_type 'proportion') is the
    proportion of the predictors of the model, selected at random in each repeat. They must be predictors.
    :param numpy.ndarray effect_size: Effect sizes to test: the proportion of the variance of the outcome
    explained by the variables it depends on (R2, from 0 to 1, 1 not included). Cohen's f2 is R2 / (1 - R2).
    :param numpy.ndarray sample_size: Sample sizes to test. As there are no groups, each is the total number
    of samples. It must be at least the number of predictors + 2.
    :param float alpha: Significance threshold.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param numpy.ndarray weight: One value per variable (usually its pearson correlation with the variables
    requested). Used by the 'correlation' and 'correlation_weighted' modification types.
    :param float weight_threshold: Threshold of the absolute weight, in the 'correlation' and
    'correlation_weighted' modification types.
    :param str modification_type: Which variables the outcome depends on. 'specified' (default) means only the
    variables requested. With 'correlation', also every predictor whose absolute weight is >=
    weight_threshold. 'correlation_weighted' is the same, with the coefficient of each variable proportional to
    its weight. 'proportion' is a random proportion of the predictors.
    :param numpy.ndarray predictors: Indices of the variables which are in the model. By default, all the
    variables in data. With more variables than samples, select the predictors.
    :param random_state: Seed or numpy.random.Generator, for reproducible results.
    :param str multiple_testing_correction: If 'bonferroni', 'fdr_bh' or 'fdr_by', the results are also
    scored after adjusting the p-values of the coefficients for multiple testing with that method.
    :param cells: See anova_oneway_simulation.
    :param float class_balance: Not used. Only here so that all the workers can be called in the same way.
    :return: Dictionary of results, as in anova_oneway_simulation (the metrics are about the predictors of the
    model), and also, with the same shape as the metrics, 'Model Significant' (1 when the F test of the whole
    model is significant, so that its mean is the power of that test) and 'R2' (of the model fitted).
    :rtype: dict
    """
    n_vars = data.shape[1]
    if predictors is None:
        predictors = np.arange(n_vars)
    else:
        predictors = np.unique(np.asarray(predictors, dtype=int).ravel())
        if predictors.size == 0 or predictors.min() < 0 or predictors.max() >= n_vars:
            raise ValueError("predictors must be indices of variables in data")
    is_predictor = np.zeros(n_vars, dtype=bool)
    is_predictor[predictors] = True

    if np.any(np.atleast_1d(effect_size) < 0) or np.any(np.atleast_1d(effect_size) >= 1):
        raise ValueError("For a multivariate linear regression the effect size is an R2: it must be between 0 "
                         "and 1 (1 not included)")
    if np.any(np.atleast_1d(sample_size) < predictors.size + 2):
        raise ValueError("A model with {0} predictors requires a sample size of at least {1}. Select the "
                         "variables of the model with the predictors argument".format(predictors.size,
                                                                                      predictors.size + 2))
    weight = _check_arguments(data, variables, weight, modification_type, 0.5)
    if modification_type != 'proportion' and not np.all(is_predictor[np.atleast_1d(variables)]):
        raise ValueError("The variables the outcome depends on must be predictors of the model")
    direction = np.ones(n_vars)
    if modification_type == 'correlation' and weight is not None:
        direction[weight < 0] = -1.0
        direction[variables] = 1.0

    def modify_and_test(rng, mod_data, var_to_mod, curr_effect, n_total):
        if modification_type == 'proportion':
            # a proportion of the predictors, and not of all the variables
            n_to_mod = int(round(variables * predictors.size))
            var_to_mod = np.zeros(n_vars, dtype=bool)
            var_to_mod[rng.choice(predictors, n_to_mod, replace=False)] = True
        var_to_mod = var_to_mod & is_predictor
        # in the 'correlation' type, the coefficient of a variable has the sign of its correlation
        coefficients = weight if modification_type == 'correlation_weighted' else direction
        outcome = outcome_multiple_regression(mod_data, curr_effect, which_vars=var_to_mod,
                                              weight=coefficients, random_state=rng)
        model = multiple_linear_regression(mod_data[:, predictors], outcome)
        return (model['pvalues'], var_to_mod[predictors],
                {'Model Significant': float(model['model_pvalue'] < alpha), 'R2': model['r2']})

    return _univariate_testing_simulation(data, variables, effect_size, sample_size, 1, modify_and_test, alpha,
                                          n_repeats, weight, weight_threshold, modification_type,
                                          None, random_state, multiple_testing_correction, cells)


power_analysis_types = {'ANOVA': anova_oneway_simulation, 'PLS-DA': plsda_simulation,
                        'Linear Regression': linear_regression_simulation,
                        'Logistic Regression': logistic_regression_simulation,
                        'Multivariate Linear Regression': linear_regression_multivariate_simulation,
                        'PLS Regression': pls_regression_simulation}

