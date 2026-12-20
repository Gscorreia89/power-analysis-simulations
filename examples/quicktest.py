import os

import numpy as np

from power_analysis_simulations import power_analysis

if __name__ == "__main__":
    data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'TutorialData.csv')
    data = np.genfromtxt(data_file, delimiter=",")

    effect_size = np.array([0.2, 0.5, 0.8])
    sample_size = np.array([20, 50, 100])

    # Power analysis for the first 10 variables only, to keep it quick
    results = power_analysis(data[:, :10], effect_size, sample_size, alpha=0.05, n_repeats=15, random_state=0)

    # Average over the Monte Carlo repeats and over the variables
    for metric in ('True Positive Rate', 'False Positive Rate'):
        mean_metric = np.mean([res[metric].mean(axis=2) for res in results], axis=0)
        print(metric + ' (rows: effect size ' + str(effect_size) + ', columns: sample size ' + str(sample_size) + ')')
        print(np.round(mean_metric, 3))
