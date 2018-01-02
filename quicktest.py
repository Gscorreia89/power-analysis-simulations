from simulateLogNormal import *
import matplotlib.pyplot as plt

dataArray = np.genfromtxt('TutorialData.csv', delimiter=",")

ole = simulateLogNormal(dataArray, 'Estimate', 139)
ole2 = simulateLogNormal(dataArray, 'ShrinkageOAS', 50)
ole3 = simulateLogNormal(dataArray, 'ShrinkageLedoitWolf', 50)