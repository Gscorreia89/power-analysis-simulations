from simulateLogNormal import *
import matplotlib.pyplot as plt
from power_analysis_workers import _anova_oneway_simulation

data = np.genfromtxt('TutorialData.csv', delimiter=",")

#simdata = simulateLogNormal(data, 'Estimate', 5000)
#simdata = simulateLogNormal(data, 'ShrinkageOAS', 50)
#simdata = simulateLogNormal(data, 'ShrinkageLedoitWolf', 50)

n_vars = data.shape[1]
# Generate the simulated data

##Simulation of a new data set based on multivariate normal distribution
simulated_data, correlation_matrix = simulateLogNormal(data, 'Estimate', 5000)



z = _anova_oneway_simulation(simulated_data, 0, np.array([10, 10]), np.array([100]), alpha=0.05,
                      n_repeats=15, weight=None, weight_threshold=0.8, modification_type='correlation')