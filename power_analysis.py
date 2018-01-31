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
from power_analysis_workers import _anova_oneway_simulation
from scoreResults import score_confusionmetrics


def power_analysis(data, effect_size, sample_size, alpha=0.05, model='ANOVA', simmodel = 'lognormal',
                   fakedata_size=5000, n_repeats=10, **kwargs):
    """

    :param data: data matrix
    :param effect_size:
    :param sample_size:
    :param alpha:
    :param model:
    :param sim_model:
    :param fakeData_size:
    :param n_repeats:
    :return:
    :rtype:

    """
    try:

        # Check if the maximum sample sizes not exceed the requested number of simulated samples
        # Add input for simulated Data generation algorithm?
        if 2 * max(sample_size) >= fakedata_size:
            fakedata_size = 2 * max(sample_size) + 500

        n_vars = data.shape[1]
        # Generate the simulated data

        ##Simulation of a new data set based on multivariate normal distribution
        # add option here
        simulated_data, correlation_matrix = simulateLogNormal(data, 'Estimate', fakedata_size, **kwargs)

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
                                                                   corr_thresh=0.8, **kwargs) for variable in range(n_vars))

        # Remove the temporary directory used to
        # store the memmaps
        try:
            shutil.rmtree(temp_folder)
        except OSError:
            pass

        return output

    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp
