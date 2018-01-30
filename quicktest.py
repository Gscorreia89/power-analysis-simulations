from simulateLogNormal import *
#import matplotlib.pyplot as plt
from power_analysis_workers import _anova_oneway_simulation

data = np.genfromtxt('TutorialData.csv', delimiter=",")

#simdata = simulateLogNormal(data, 'Estimate', 5000)
#simdata = simulateLogNormal(data, 'ShrinkageOAS', 50)
#simdata = simulateLogNormal(data, 'ShrinkageLedoitWolf', 50)

n_vars = data.shape[1]
# Generate the simulated data

##Simulation of a new data set based on multivariate normal distribution
simulated_data, correlation_matrix = simulateLogNormal(data, 'Estimate', 5000)

z = _anova_oneway_simulation(simulated_data, 0, np.array([0.1, 10]), np.array([100]), alpha=0.05,
                      n_repeats=15, weight=None, weight_threshold=0.8, modification_type=0.8)

z2 = _anova_oneway_simulation(simulated_data, 4, np.array([0.000001, 20]), np.array([100, 200]), alpha=0.05,
                      n_repeats=15, correlation=correlation_matrix[:, 4], corr_thresh=0.8)

z3 = _anova_oneway_simulation(simulated_data, 0, np.array([0.0, 0.1, 0.2, 0.5]), np.array([50, 150, 250, 1000]), alpha=0.05,
                      n_repeats=15, correlation=None, corr_thresh=0.8)