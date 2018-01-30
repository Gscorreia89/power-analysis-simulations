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
from scoreResults import score_metrics

"""
Code templates for each type of simulation, containing data selection, effect size addition or outcome simulation, 
analysis with each specific model and scoring, for specific effect and sample size combinations.
"""


def _anova_oneway_simulation(data, variables, effect_size, sample_size, alpha=0.05, n_repeats=15, weight=None,
                             weight_threshold=0.8, modification_type='correlation', class_balance=0.5):
    """
    Worker function to perform power calculations for a one-way ANOVA model, with effect size added parametrized
    using Cohen's d measure.

    :param numpy.ndarray data:
    :param int, float or numpy.ndarray variables: Which variables to modify. In case of int, only variable
    with. Float is interpreted as a proportion will all be modified by their effect size
    :param numpy.ndarray effect_size:
    :param numpy.ndarray sample_size:
    :param float alpha:
    :param int n_repeats:
    :param numpy.ndarray weight: Can be
    :param numpy.ndarray weight_threshold: Used in all modification methods invol
    :param str modification_type: How to mo. Single means only the variables requested are modified. Proportion means
    that a set of
    :param float class_balance:
    :return:
    """

    try:

        if modification_type not in ['correlation', 'specified', 'proportion', 'correlation_weighted']:
            raise ValueError("modification_type argument not supported")
        if modification_type == 'proportion' and not isinstance(variables, float):
            raise TypeError("When using \'proportion\' as modification_type \'variables\' must be a float")

        # get the list of metrics calculated in scoreResults and update
        results = dict.fromkeys(score_metrics)
        for key in results.keys():
            results[key] = np.zeros((effect_size.size, sample_size.size, n_repeats))

        n_vars = data.shape[1]
        # Loop over effect size, sample size and finally each monte carlo repeat
        for eff_idx, curr_effect in np.ndenumerate(effect_size):
            for ssize_idx, curr_ssize in np.ndenumerate(sample_size):
                for rep_idx in range(n_repeats):

                    # Select samples to use
                    ## Select a subset of the simulated spectra
                    # TODO: check the dimensions to ensure everything works with class imbalance
                    mod_data = np.copy(data[np.random.choice(data.shape[0], 2 * curr_ssize), :])
                    # if any option other than proportion
                    if modification_type is not 'proportion':
                        # Modify only variables above a certain threshold of correlation
                        var_to_mod = np.zeros(n_vars, dtype='int')
                        var_to_mod[variables] = 1

                        expected_hits = np.zeros(n_vars, dtype='int')
                        expected_hits[var_to_mod] = 1
                        # If correlation and correlation_weighted
                        if weight is not None and modification_type in ["correlation", "correlation_weighted"]:
                            var_to_mod |= abs(weight) >= weight_threshold

                        expected_hits = var_to_mod
                    #
                    if modification_type is 'correlation_weighted':
                        mod_data = effect_cohen_d(mod_data, curr_effect, which_vars=var_to_mod,
                                                  which_samples=range(curr_ssize), standardized=True,
                                                  noise=0, weight=weight)
                    else:
                        mod_data = effect_cohen_d(mod_data, curr_effect, which_vars=var_to_mod,
                                                  which_samples=range(curr_ssize), standardized=True,
                                                  noise=0, weight=None)

                    if modification_type is 'proportion':
                        np.any(mod_data != data, axis=0)  # check which variables where actually modified in proportion case

                    # recalculate the correlation following the modification, to use in scoring
                    corr_postmod = np.corrcoef(mod_data)[:, var_to_mod]

                    # Would it be possible to pass a model selection criteria?
                    # P-values for the one-way ANOVA
                    pvals = scistats.f_oneway(mod_data[np.arange(curr_ssize), :],
                                              mod_data[np.arange(curr_ssize, 2 * curr_ssize), :])[1]

                    scored_res = score_metrics(result_vector=pvals, expected_hits=expected_hits,
                                               weight_vector=corr_postmod,
                                               alpha=alpha, weighting_threshold=weight_threshold,
                                               weighting_scheme=modification_type)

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
                    # if noise in predictors
                    # add here
                    # P-values for the one-way ANOVA
                    pvals = scistats.f_oneway(mod_data[np.arange(curr_ssize), :],
                                              mod_data[np.arange(curr_ssize, 2 * curr_ssize), :])[1]

                    scored_res = score_metrics(result_vector=pvals, expected_hits=expected_hits,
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


def _linear_regression_multivariate_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15,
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


"""
if __name__=="__main__":
    PCalc_2Group(data, EffectSizes, SampSizes, SignThreshold, nSimSamp, nRepeat)			# run the main function
"""

power_analysis_types = {'ANOVA': _anova_oneway_simulation, 'Linear Regression': _linear_regression_simulation}

