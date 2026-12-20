import os
import tempfile

from joblib import load, dump, Parallel, delayed, effective_n_jobs
import numpy as np

from power_analysis_simulations.simulation.lognormal import simulateLogNormal
from power_analysis_simulations.simulation.zero_inflated import simulateZeroInflated
from power_analysis_simulations.simulation.kde_copula import simulateKDECopula
from power_analysis_simulations.workers import power_analysis_types

# Models with a continuous outcome: the sample size is the total number of samples
_models_without_groups = ('Linear Regression', 'Multivariate Linear Regression', 'PLS Regression')
# Models where, by default, only the variables requested have an effect
_models_specified_by_default = ('Multivariate Linear Regression', 'PLS Regression')


def power_analysis(data, effect_size, sample_size, alpha=0.05, model='ANOVA', simmodel='lognormal',
                   fakedata_size=5000, n_repeats=10, covtype='Estimate', n_jobs=-1, random_state=None,
                   copula='gaussian', copula_df=None, variables_to_calculate=None, verbose=0,
                   simulated_data=None, **kwargs):
    """

    Power analysis by simulation. A large dataset is simulated from a distribution fitted to the data provided.
    Then, for each variable (or set of variables) in turn, an effect is added to it and to the variables
    correlated with it, and the analysis is repeated and scored for each combination of effect and sample size.

    :param numpy.ndarray data: data matrix (samples in rows, variables in columns)
    :param effect_size: Effect size or vector of effect sizes to test. Cohen's d, except for
    'Linear Regression' (correlation with the outcome), for 'Multivariate Linear Regression' and 'PLS Regression'
    (R2 of the outcome) and for 'Logistic Regression' with effect_size_type='odds_ratio'.
    :param sample_size: Sample size or vector of sample sizes to test: the number of samples per group, except
    for 'Linear Regression', 'Multivariate Linear Regression' and 'PLS Regression', which have no groups, where
    it is the total number of samples (of the training set, for 'PLS Regression').
    :param float alpha: Significance threshold.
    :param str model: Type of analysis. 'ANOVA' (one test per variable, see
    workers.anova_oneway_simulation) or 'PLS-DA' (classification of the samples of a test set,
    which requires the pyChemometrics package, see workers.plsda_simulation),
    'Linear Regression' (one test per variable against a continuous outcome, see
    workers.linear_regression_simulation) or 'Logistic Regression' (one logistic regression per
    variable for 2 groups, see workers.logistic_regression_simulation) or
    'Multivariate Linear Regression' (a single linear regression of a continuous outcome on several variables
    together, see workers.linear_regression_multivariate_simulation) or 'PLS Regression' (prediction of a
    continuous outcome in a test set with a PLS regression model, see workers.pls_regression_simulation).
    :param str simmodel: Model used to simulate the data. 'lognormal' (see simulateLogNormal), 'zeroinflated',
    for data without negative values and with variables which are exactly 0 in part of the samples
    (see simulateZeroInflated), or 'kdecopula', a Gaussian copula where the distribution of each variable is a
    kernel density estimate (see simulateKDECopula).
    :param int fakedata_size: Number of samples to simulate. It is increased if it is not enough for the
    largest sample size.
    :param int n_repeats: Number of Monte Carlo repeats for each effect and sample size combination.
    :param str covtype: Covariance estimator used to simulate the data. See simulateLogNormal.
    :param int n_jobs: Number of processes to use. -1 means all the CPUs.
    :param random_state: Seed, for reproducible results.
    :param str copula: Dependence between the simulated variables. 'gaussian' or 't', where extreme values of
    different variables occur together more often. See copulas.py.
    :param float copula_df: Degrees of freedom of the 't' copula. By default, estimated from the data.
    :param variables_to_calculate: Which variables to calculate. By default (None), every variable in turn. A
    vector of indices calculates only those variables, also one at a time. A matrix of indices (or a list of
    vectors of indices) calculates one signature per row: all the variables in a row are modified together.
    :param numpy.ndarray simulated_data: Data matrix to draw the samples from, in place of simulating a new one
    (for example, the first output of simulateLogNormal). To repeat different analyses with exactly the same
    simulated data, and without the time to simulate them again. When this is used, data can be None and
    simmodel, fakedata_size, covtype and the copula arguments are not used.
    :param int verbose: Progress messages of the parallel computation (see joblib.Parallel).
    :param kwargs: Other arguments for the simulation worker (for example weight_threshold, modification_type
    or multiple_testing_correction for 'ANOVA', and n_components or n_components_criteria for 'PLS-DA').
    :return: List with one dictionary of results per variable or signature calculated. Each dictionary has one
    array per scoring metric, of shape (number of effect sizes, number of sample sizes, n_repeats), and the
    'Effect Size' and 'Sample Size' tested. See the worker of each model for the other contents.
    :rtype: list
    """

    if model not in power_analysis_types:
        raise ValueError("model argument not supported")
    worker = power_analysis_types[model]
    simulation_models = {'lognormal': simulateLogNormal, 'zeroinflated': simulateZeroInflated,
                         'kdecopula': simulateKDECopula}
    if simmodel not in simulation_models:
        raise ValueError("simmodel argument not supported")

    effect_size = np.atleast_1d(effect_size)
    sample_size = np.atleast_1d(sample_size)

    # Check if the maximum sample sizes not exceed the requested number of simulated samples
    # 2 groups, except in the linear regressions, where the sample size is the total number of samples
    samples_required = (1 if model in _models_without_groups else 2) * sample_size.max()
    if model in ('PLS-DA', 'PLS Regression'):
        # the training set and a test set with different samples
        samples_required = samples_required + int(round(kwargs.get('test_set_proportion', 1) * samples_required))

    if simulated_data is not None:
        simulated_data = np.asarray(simulated_data, dtype=float)
        if simulated_data.ndim != 2:
            raise ValueError("simulated_data must be a matrix, with samples in rows and variables in columns")
        if samples_required > simulated_data.shape[0]:
            raise ValueError("simulated_data has {0} samples, but {1} are required for the largest sample "
                             "size".format(simulated_data.shape[0], samples_required))
        n_vars = simulated_data.shape[1]
    else:
        data = np.asarray(data, dtype=float)
        n_vars = data.shape[1]
        if samples_required >= fakedata_size:
            fakedata_size = int(samples_required + 500)

    if variables_to_calculate is None:
        variables_to_calculate = range(n_vars)
    elif not isinstance(variables_to_calculate, (list, tuple)):
        variables_to_calculate = np.asarray(variables_to_calculate)
        if variables_to_calculate.ndim == 0:
            variables_to_calculate = variables_to_calculate.reshape(1)
    # Each element is a single variable, or the vector of variables of a signature
    variables_to_calculate = [np.asarray(variables, dtype=int) if np.ndim(variables) > 0 else int(variables)
                              for variables in variables_to_calculate]

    # One independent random stream for the data simulation and for each variable or signature
    seeds = np.random.SeedSequence(random_state).spawn(len(variables_to_calculate) + 1)

    if simulated_data is None:
        # Simulation of a new data set with the model requested
        # the simulation models which can work in parallel use the same number of jobs as the analysis
        simulation_arguments = {'n_jobs': n_jobs} if simmodel in ('kdecopula', 'zeroinflated') else {}
        simulated_data = simulation_models[simmodel](data, covtype, fakedata_size,
                                                     random_state=np.random.default_rng(seeds[0]),
                                                     copula=copula, df=copula_df, return_correlation=False,
                                                     **simulation_arguments)[0]

    # The correlation between variables is only used by these types of modification
    default_modification = 'specified' if model in _models_specified_by_default else 'correlation'
    use_weights = kwargs.get('modification_type', default_modification) in ('correlation', 'correlation_weighted')

    # With few variables or signatures, each combination of effect and sample size is a separate task, so
    # that all the processes are used. The results are the same in both cases
    n_tasks = len(variables_to_calculate)
    all_cells = [(eff_idx, ssize_idx) for eff_idx in range(effect_size.size) for ssize_idx in range(sample_size.size)]
    split_cells = n_tasks < 2 * effective_n_jobs(n_jobs) and len(all_cells) > 1
    task_cells = [[cell] for cell in all_cells] if split_cells else [None]

    def tasks(shared_data):
        for index, variables, weight in _correlation_with(simulated_data, variables_to_calculate, use_weights):
            if weight is not None and weight.ndim == 2:
                # A signature: the workers use, for each variable, its strongest correlation with the variables
                # of the signature. Only that is sent to each task, and not the whole matrix
                weight = weight[np.arange(weight.shape[0]), np.argmax(np.abs(weight), axis=1)]
            for cells in task_cells:
                yield delayed(worker)(data=shared_data, variables=variables, effect_size=effect_size,
                                      sample_size=sample_size, alpha=alpha, n_repeats=n_repeats, weight=weight,
                                      random_state=seeds[index + 1], cells=cells, **kwargs)

    # Generate a shared memory array to avoid duplicating the simulated data.
    # The temporary directory used to store the memmap is always removed at the end
    with tempfile.TemporaryDirectory() as temp_folder:
        data_fname = os.path.join(temp_folder, 'simdata_mmap.mmap')
        dump(simulated_data, data_fname)
        simdata_memmap = load(data_fname, mmap_mode='r')

        try:
            # Run the simulation in parallel
            parts = Parallel(n_jobs=n_jobs, verbose=verbose)(tasks(simdata_memmap))
        finally:
            del simdata_memmap

    # Join the results of the tasks of each variable or signature
    output = [_merge_results(parts[start:start + len(task_cells)])
              for start in range(0, len(parts), len(task_cells))]

    return output


def _correlation_with(simulated_data, variables_to_calculate, use_weights, block_size=256):
    """
    Correlation of every variable with the variables of each element of variables_to_calculate, calculated for
    a few elements at a time. The complete correlation matrix is never calculated, as it can be very large
    and only these columns are used.

    :return: Generator of (position, variables, matrix or vector of correlations, or None if not use_weights)
    """
    if not use_weights:
        for index, variables in enumerate(variables_to_calculate):
            yield index, variables, None
        return

    # Standardize, so that the correlation is a product of matrices. Constant variables get a correlation of 0
    centered = simulated_data - simulated_data.mean(axis=0)
    norms = np.sqrt((centered ** 2).sum(axis=0))
    standardized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    del centered

    for start in range(0, len(variables_to_calculate), block_size):
        block = variables_to_calculate[start:start + block_size]
        block_variables = np.unique(np.concatenate([np.atleast_1d(variables) for variables in block]))
        correlation = np.clip(standardized.T @ standardized[:, block_variables], -1, 1)
        for offset, variables in enumerate(block):
            columns = np.searchsorted(block_variables, variables)
            weight = np.array(correlation[:, columns])
            # each variable has a correlation of 1 with itself, even if it is constant
            if np.ndim(variables) > 0:
                weight[variables, np.arange(np.size(variables))] = 1.0
            else:
                weight[variables] = 1.0
            yield start + offset, variables, weight


def _merge_results(parts):
    """
    Join the results of the same variable, calculated in separate tasks for different combinations of effect
    and sample size. Each task leaves the combinations it did not calculate as 0.
    """
    merged = {}
    for key, value in parts[0].items():
        if isinstance(value, dict):
            merged[key] = _merge_results([part[key] for part in parts])
        elif isinstance(value, np.ndarray) and value.ndim == 3:
            merged[key] = sum(part[key] for part in parts[1:]) + value if len(parts) > 1 else value
        else:
            merged[key] = value
    return merged
