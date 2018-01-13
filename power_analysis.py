import os
import shutil
import tempfile

# Set up multiprocessing enviroment
import multiprocessing

from joblib import load, dump, Parallel, delayed
from joblib import Parallel, delayed
import numpy as np
import scipy.stats as scistats

from simulateLogNormal import simulateLogNormal
from simulateEffect import effect_cohen_d, effect_regression_model
from scoreResults import scoreResults, score_metrics


def power_analysis(data, effect_size, sample_size, alpha=0.05, model='ANOVA', fakedata_size=5000, n_repeats=10):
    """

    :param data:
    :param effect_size:
    :param sample_size:
    :param alpha:
    :param fakeData_size:
    :param n_repeats:
    :return:

    """
    try:

        # Check if the maximum sample sizes not exceed the requested number of simulated samples
        # Add input for simulated Data generation algorithm?
        if 2 * max(sample_size) >= fakedata_size:
            fakedata_size = 2 * max(sample_size) + 500

        n_vars = data.shape[1]
        # Generate the simulated data

        ##Simulation of a new data set based on multivariate normal distribution
        simulated_data, correlation_matrix = simulateLogNormal(data, 'Estimate', fakedata_size)

        # prepare parallel engine
        # n_jobs=-1 means using all CPUs or any other number>1 to specify the number of CPUs to use

        if multiprocessing.cpu_count() - 1 <= 0:
            cores = 1
        else:
            cores = multiprocessing.cpu_count()

        # Generate a shared memory array to avoid duplicating the simulated data
        temp_folder = tempfile.mkdtemp()
        data_fname = os.path.join(temp_folder, 'simdata_mmap.mmap')

        if os.path.exists(data_fname):
            os.unlink(data_fname)
        dump(simulated_data, data_fname)
        simdata_memmap = load(data_fname, mmap_mode='r+')

        # Run the simulation in parallel - each core will handle 1 variable
        output = Parallel(n_jobs=cores)(delayed(_anova_oneway_simulation)(data=simdata_memmap, variable=variable,
                                                                   effect_size=effect_size,
                                                                   sample_size=sample_size,
                                                                   alpha=alpha, n_repeats=n_repeats,
                                                                   correlation=correlation_matrix[:, variable],
                                                                   corr_thresh=0.8) for variable in range(n_vars))

        return output
        # Remove the temporary directory used to
        # store the memmaps
        try:
            shutil.rmtree(temp_folder)
        except OSError:
            pass
        return None

    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def _anova_oneway_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15, correlation=None,
                      corr_thresh=0.8, modification_type='correlation', class_imbalance=False):
    """
    Worker function to perform power calculations for a one-way ANOVA model, with effect size added parametrized
    using Cohen's d measure.

    :param data:
    :param variable:
    :param effect_size:
    :param sample_size:
    :param alpha:
    :param n_repeats:
    :param correlation: Can be
    :param corr_thresh:
    :param modification_type:
    :return:
    """

    try:

        if modification_type not in ['correlation', 'single', 'proportion', 'correlation_weighted']:
            raise ValueError('modification_type argument not supported')

        # get the list of metrics calculated in scoreResults and update
        results = dict.fromkeys(score_metrics)
        for key in results.keys():
            results[key] = np.zeros((effect_size.size, sample_size.size, n_repeats))

        n_vars = data.shape[1]

        for eff_idx, curr_effect in np.ndenumerate(effect_size):
            for ssize_idx, curr_ssize in np.ndenumerate(sample_size):
                for rep_idx in range(n_repeats):

                    # Select samples to use
                    ## Select a subset of the simulated spectra
                    mod_data = np.copy(data[np.random.choice(data.shape[0], 2 * curr_ssize), :])

                    # Modify only variables above a certain threshold of correlation
                    var_to_mod = np.zeros(n_vars, dtype='int')
                    var_to_mod[variable] = 1

                    expected_hits = np.zeros(n_vars, dtype='int')
                    expected_hits[var_to_mod] = 1

                    if correlation is not None and modification_type == "correlation":
                        var_to_mod |= abs(correlation) >= corr_thresh

                    expected_hits = var_to_mod

                    mod_data = effect_cohen_d(mod_data, curr_effect, which_vars=var_to_mod,
                                              which_samples=range(curr_ssize), standardized=True,
                                              noise=0, weight=None)

                    # P-values for the one-way ANOVA
                    pvals = scistats.f_oneway(mod_data[np.arange(curr_ssize), :],
                                              mod_data[np.arange(curr_ssize, 2 * curr_ssize), :])[1]

                    scored_res = scoreResults(result_vector=pvals, expected_hits=expected_hits,  weight_vector=correlation,
                                              alpha=alpha, weighting_scheme=corr_thresh)

                    for key in scored_res.keys():
                        results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]

        # process the results...

        return results
    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def _linear_regression_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15, correlation=None,
                      corr_thresh=0.8, modification_type='correlation'):
    try:
        # get the list of metrics calculated in scoreResults and update
        results = dict.fromkeys(score_metrics)
        for key in results.keys():
            results[key] = np.zeros((effect_size.size, sample_size.size, n_repeats))

        n_vars = data.shape[1]

        for eff_idx, curr_effect in np.ndenumerate(effect_size):
            for ssize_idx, curr_ssize in np.ndenumerate(sample_size):
                for rep_idx in range(n_repeats):

                    # Select samples to use
                    ## Select a subset of the simulated spectra
                    mod_data = np.copy(data[np.random.choice(data.shape[0], 2 * curr_ssize), :])

                    # Modify only variables above a certain threshold of correlation
                    var_to_mod = np.zeros(n_vars, dtype='int')
                    var_to_mod[variable] = 1

                    expected_hits = np.zeros(n_vars, dtype='int')
                    expected_hits[var_to_mod] = 1

                    if correlation is not None and modification_type == "correlation":
                        var_to_mod |= abs(correlation) >= corr_thresh
                        expected_hits

                    mod_data = effect_regression_model(mod_data, curr_effect, which_vars=var_to_mod,
                                              which_samples=range(curr_ssize), standardized=True,
                                              noise=0, weight=correlation)

                    # P-values for the one-way ANOVA
                    pvals = scistats.f_oneway(mod_data[np.arange(curr_ssize), :],
                                              mod_data[np.arange(curr_ssize, 2 * curr_ssize), :])[1]

                    scored_res = scoreResults(result_vector=pvals, expected_hits=expected_hits,
                                              weight_vector=correlation,
                                              alpha=alpha, weighting_scheme=corr_thresh)

                    for key in scored_res.keys():
                        results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]

        # process the results...
        return None
    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def _logistic_regression_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15,
                                               correlation=None,
                                               corr_thresh=0.8, modification_type='correlation'):
    try:

        return None
    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def _linear_regression_multivariate_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15, correlation=None,
                      corr_thresh=0.8, modification_type='correlation'):
    try:

        return None
    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


"""
if __name__=="__main__":
    PCalc_2Group(data, EffectSizes, SampSizes, SignThreshold, nSimSamp, nRepeat)			# run the main function
"""

power_analysis_types = {'ANOVA': _anova_oneway_simulation, 'Linear Regression': _linear_regression_simulation}
