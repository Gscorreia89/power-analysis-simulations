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
from simulateEffect import effect_cohen_d
from scoreResults import *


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
        # TODO: purge this and add sample generation beforehand maybe?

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

        output = Parallel(n_jobs=cores)(delayed(_anova_simulation)(data=simdata_memmap, variable=variable,
                                                                   effect_size=effect_size,
                                                                   sample_size=sample_size,
                                                                   alpha=alpha, n_repeats=n_repeats,
                                                                   correlation=correlation_matrix[:, variable],
                                                                   corr_thresh=0.8) for variable in range(n_vars))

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


def _anova_simulation(data, variable, effect_size, sample_size, alpha=0.05, n_repeats=15, correlation=None,
                      corr_thresh=0.8, modification_type='t'):
    """

    :param data:
    :param variable:
    :param effect_size:
    :param sample_size:
    :param alpha:
    :param n_repeats:
    :param correlation:
    :param corr_thresh:
    :param modification_type:
    :return:
    """
    try:

        metrics = ['True Positive Rate', 'False Positve Rate', 'True Negative Rate', 'False Negative Rate',
         'Positive Predictive Value', 'Negative Predictive Value', 'False Discovery Rate', 'False Omission Rate',
        'Accuracy', 'F1']

        results = dict.fromkeys(metrics)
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

                    if correlation is not None:
                        var_to_mod |= abs(correlation) >= corr_thresh

                    mod_data = effect_cohen_d(mod_data, curr_effect, which_vars=var_to_mod.astype(int),
                                              which_samples=range(curr_ssize), standardized=True,
                                              noise=0, weight=correlation)

                    # P-vals
                    pvals = scistats.f_oneway(mod_data[np.arange(curr_ssize), :],
                                              mod_data[np.arange(curr_ssize, 2 * curr_ssize), :])[1]

                    expected_hits = np.zeros(n_vars, dtype='int')
                    expected_hits[var_to_mod] = 1

                    scored_res = scoreResults(result_vector=1, expected_hits=expected_hits,  weight_vector=correlation,
                                              alpha=alpha, weighting_scheme=corr_thresh)

                    for key in scored_res.keys():
                        results[key][eff_idx, ssize_idx, rep_idx] = scored_res[key]

        return results
    except TypeError as terp:
        raise terp
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp

"""

def f_multiproc(sampSizes, signThreshold, effectSizes, numVars, nRepeats, nSampSizes, nEffSizes, Samples_seg, correlationMat_seg, currCore):

    for currEff in range(0,nEffSizes):
        for currSampSize in range(0,nSampSizes):
            # define the structural data multiplerepeats
        class MUltiplerepeats(object):
                def __init__(self,Results,Bonferroni,BenjHoch,BenjYek,noCorrection):
                    self.Results = Results
                self.Bonferroni = Bonferroni
                    self.BenjHoch = BenjHoch
                self.BenjYek = BenjYek
                    self.noCorrection = noCorrection
            multiplerepeats=MUltiplerepeats({'TP':np.zeros(nRepeats),'FP':np.zeros(nRepeats),'TN':np.zeros(nRepeats),'FN':np.zeros(nRepeats),'FD':np.zeros(nRepeats)},\
                                        {'TP':np.zeros(nRepeats),'FP':np.zeros(nRepeats),'TN':np.zeros(nRepeats),'FN':np.zeros(nRepeats),'FD':np.zeros(nRepeats)},\
                                            {'TP':np.zeros(nRepeats),'FP':np.zeros(nRepeats),'TN':np.zeros(nRepeats),'FN':np.zeros(nRepeats),'FD':np.zeros(nRepeats)},\
                                            {'TP':np.zeros(nRepeats),'FP':np.zeros(nRepeats),'TN':np.zeros(nRepeats),'FN':np.zeros(nRepeats),'FD':np.zeros(nRepeats)},\
                                            {'TP':np.zeros(nRepeats),'FP':np.zeros(nRepeats),'TN':np.zeros(nRepeats),'FN':np.zeros(nRepeats),'FD':np.zeros(nRepeats)})

        for currRepeat in range(0, nRepeats):
                ## Select a subset of the simulated spectra
                selectIndex = randperm(len(Samples_seg[currCore]), 2 * sampSizes[0][currSampSize])

                if (type(selectIndex).__name__ != 'ndarray'):
                    selectIndex = np.array(selectIndex)
                SelSamples = Samples_seg[currCore][selectIndex]                    # matrix slicing

                        ##Assume class balanced, modify proportion of group here
                GroupId = np.ones((len(SelSamples),1))
                for i in range(int(floor(len(SelSamples)/2)), len(SelSamples)):
                    GroupId[i][0] = 2

                    ##Introduce change
                corrVector = np.array([])
                corrVector = correlationMat_seg[currCore][:,currVar]
                    
                        
                ## stdSelSamples = np.std(SelSamples, axis=0, ddof=1)
                for k in range(0,numVars):
                    if (corrVector[k]>0.8):
                        for j in range(0, len(GroupId)):
                            if (GroupId[j][0]==2):
                                stdSelSamples = np.std(SelSamples, axis=0, ddof=1)
                                SelSamples[j][k] = SelSamples[j][k] + effectSizes[0][currEff]*stdSelSamples[k]
    
                    ##Initialize p value vector for this round
                                        
                p = np.zeros((1,numVars))
                for var2check in range(0,numVars):
                    tempSamples1 = []
                    tempSamples2 = []
                    for i in range(0, len(SelSamples)):
                        if (GroupId[i][0]==1):
                            tempSamples1.append(SelSamples[i][var2check])
                        if (GroupId[i][0]==2):
                        tempSamples2.append(SelSamples[i][var2check])
                    p[0][var2check] = scistats.f_oneway(tempSamples1,tempSamples2)[1]
                        
                        
                pUnc = p                ##pUnc and p have 1xnumVars elements
                pBonf = p * numVars     ##pBonf has 1xnumVars elements
                    
                    
                h1, crit_p, adj_ci_cvrg, pBY = fdr_bh(p, 0.05, 'dep')
                h1, crit_p, adj_ci_cvrg, pBH = fdr_bh(p, 0.05, 'pdep')
                    
                                    
                uncTNTot, uncTPTot, uncFPTot, uncFNTot, uncFDTot = calcConfMatrixUniv(pUnc, corrVector, signThreshold, 0.8)
                bonfTNTot, bonfTPTot, bonfFPTot, bonfFNTot, bonfFDTot = calcConfMatrixUniv(pBonf, corrVector, signThreshold, 0.8)

                byTNTot, byTPTot, byFPTot, byFNTot, byFDTot = calcConfMatrixUniv(pBY, corrVector, signThreshold, 0.8)
                bhTNTot, bhTPTot, bhFPTot, bhFNTot, bhFDTot = calcConfMatrixUniv(pBH, corrVector, signThreshold, 0.8)

                try:
                    multiplerepeats.noCorrection['TP'][currRepeat] = uncTPTot
                except IndexError:
                    multiplerepeats.noCorrection['TP'] = np.append(multiplerepeats.noCorrection['TP'], uncTPTot)  #if array index exceeds upper bound, extend the array
                try:
                    multiplerepeats.noCorrection['FP'][currRepeat] = uncFPTot
                except IndexError:
                    multiplerepeats.noCorrection['FP'] = np.append(multiplerepeats.noCorrection['FP'], uncFPTot)
                try:
                    multiplerepeats.noCorrection['TN'][currRepeat] = uncTNTot
                except IndexError:
                    multiplerepeats.noCorrection['TN'] = np.append(multiplerepeats.noCorrection['TN'], uncTNTot)
                try:
                    multiplerepeats.noCorrection['FN'][currRepeat] = uncFNTot
                except IndexError:
                    multiplerepeats.noCorrection['FN'] = np.append(multiplerepeats.noCorrection['FN'], uncFNTot)
                try:
                    multiplerepeats.noCorrection['FD'][currRepeat] = uncFDTot
                except IndexError:
                    multiplerepeats.noCorrection['FD'] = np.append(multiplerepeats.noCorrection['FD'], uncFDTot)


                try:
                    multiplerepeats.Bonferroni['TP'][currRepeat] = bonfTPTot
                except IndexError:
                    multiplerepeats.Bonferroni['TP'] = np.append(multiplerepeats.Bonferroni['TP'], bonfTPTot)
                try:
                    multiplerepeats.Bonferroni['FP'][currRepeat] = bonfFPTot
                except IndexError:
                    multiplerepeats.Bonferroni['FP'] = np.append(multiplerepeats.Bonferroni['FP'], bonfFPTot)
                try:
                    multiplerepeats.Bonferroni['TN'][currRepeat] = bonfTNTot
                except IndexError:
                    multiplerepeats.Bonferroni['TN'] = np.append(multiplerepeats.Bonferroni['TN'], bonfTNTot)
                try:
                    multiplerepeats.Bonferroni['FN'][currRepeat] = bonfFNTot
                except IndexError:
                    multiplerepeats.Bonferroni['FN'] = np.append(multiplerepeats.Bonferroni['FN'], bonfFNTot)
                try:
                    multiplerepeats.Bonferroni['FD'][currRepeat] = bonfFDTot
                except IndexError:
                    multiplerepeats.Bonferroni['FD'] = np.append(multiplerepeats.Bonferroni['FD'], bonfFDTot)

                try:
                    multiplerepeats.BenjHoch['TP'][currRepeat] = bhTPTot
                except IndexError:
                    multiplerepeats.BenjHoch['TP'] = np.append(multiplerepeats.BenjHoch['TP'], bhTPTot)
                try:
                    multiplerepeats.BenjHoch['FP'][currRepeat] = bhFPTot
                except IndexError:
                    multiplerepeats.BenjHoch['FP'] = np.append(multiplerepeats.BenjHoch['FP'], bhFPTot)
                try:
                    multiplerepeats.BenjHoch['TN'][currRepeat] = bhTNTot
                except IndexError:
                    multiplerepeats.BenjHoch['TN'] = np.append(multiplerepeats.BenjHoch['TN'], bhTNTot)
                try:
                    multiplerepeats.BenjHoch['FN'][currRepeat] = bhFNTot
                except IndexError:
                    multiplerepeats.BenjHoch['FN'] = np.append(multiplerepeats.BenjHoch['FN'], bhFNTot)
                try:
                    multiplerepeats.BenjHoch['FD'][currRepeat] = bhFDTot
                except IndexError:
                    multiplerepeats.BenjHoch['FD'] = np.append(multiplerepeats.BenjHoch['FD'], bhFDTot)

                try:
                    multiplerepeats.BenjYek['TP'][currRepeat] = byTPTot
                except IndexError:
                    multiplerepeats.BenjYek['TP']= np.append(multiplerepeats.BenjYek['TP'], byTPTot)
                try:
                    multiplerepeats.BenjYek['FP'][currRepeat] = byFPTot
                except IndexError:
                    multiplerepeats.BenjYek['FP'] = np.append(multiplerepeats.BenjYek['FP'], byFPTot)
                try:
                    multiplerepeats.BenjYek['TN'][currRepeat] = byTNTot
                except IndexError:
                    multiplerepeats.BenjYek['TN'] = np.append(multiplerepeats.BenjYek['TN'], byTNTot)
                try:
                        multiplerepeats.BenjYek['FN'][currRepeat] = byFNTot
                    except IndexError:
                        multiplerepeats.BenjYek['FN'] = np.append(multiplerepeats.BenjYek['FN'], byFNTot)
                    try:
                        multiplerepeats.BenjYek['FD'][currRepeat] = byFDTot
                    except IndexError:
                        multiplerepeats.BenjYek['FD'] = np.append(multiplerepeats.BenjYek['FD'], byFDTot)
                ##end of for currRepeat in range(0, nRepeats):
                    
                    #get multiplerepeats.Bonferroni keys/fields
                stats = []
                for key, value in multiplerepeats.Bonferroni.iteritems():
                    stats.append(key)
                for currstat in stats:
                    uncStruct[currstat][currEff][currSampSize] = np.mean(multiplerepeats.noCorrection[currstat])
                    uncStruct['S'+currstat][currEff][currSampSize] = np.std(multiplerepeats.noCorrection[currstat])
                        
                    bonfStruct[currstat][currEff][currSampSize] = np.mean(multiplerepeats.Bonferroni[currstat])
                    bonfStruct['S'+currstat][currEff][currSampSize] = np.std(multiplerepeats.Bonferroni[currstat])
                        
                    byStruct[currstat][currEff][currSampSize] = np.mean(multiplerepeats.BenjYek[currstat])
                    byStruct['S'+currstat][currEff][currSampSize] = np.std(multiplerepeats.BenjYek[currstat])
                        
                    bhStruct[currstat][currEff][currSampSize] = np.mean(multiplerepeats.BenjHoch[currstat])
                    bhStruct['S'+currstat][currEff][currSampSize] = np.std(multiplerepeats.BenjHoch[currstat])
                        
        ## end of for currEff in range(0,nEffSizes):
        stats = []
        for key, value in uncStruct.iteritems():
                        stats.append(key)
        for i in range(0, len(stats)):
            try:
                storeVar[0][i] = uncStruct[stats[i]] 
            except IndexError:
                if (nEffSizes == 1 and nSampSizes == 1):
                    storeVar = np.append(storeVar, np.zeros((4,1)), axis =1)                
                elif (nEffSizes > 1 or nSampSizes > 1):
                    storeVar = np.append(storeVar, np.zeros((4,1, nEffSizes, nSampSizes)), axis=1)                
                storeVar[0][i] = uncStruct[stats[i]]
                
            try:
                storeVar[1][i] = bonfStruct[stats[i]] 
            except IndexError:
                if (nEffSizes == 1 and nSampSizes == 1):
                    storeVar = np.append(storeVar, np.zeros((4,1)), axis =1)                
                elif (nEffSizes > 1 or nSampSizes > 1):
                    storeVar = np.append(storeVar, np.zeros((4,1, nEffSizes, nSampSizes)), axis=1)                
                storeVar[1][i] = bonfStruct[stats[i]]
                
            try:
                storeVar[2][i] = bhStruct[stats[i]] 
            except IndexError:
                if (nEffSizes == 1 and nSampSizes == 1):
                    storeVar = np.append(storeVar, np.zeros((4,1)), axis =1)                
                elif (nEffSizes > 1 or nSampSizes > 1):
                    storeVar = np.append(storeVar, np.zeros((4,1, nEffSizes, nSampSizes)), axis=1)                
                storeVar[2][i] = bhStruct[stats[i]]
                
            try:
                storeVar[3][i] = byStruct[stats[i]] 
            except IndexError:
                if (nEffSizes == 1 and nSampSizes == 1):
                    storeVar = np.append(storeVar, np.zeros((4,1)), axis =1)                
                elif (nEffSizes > 1 or nSampSizes > 1):
                    storeVar = np.append(storeVar, np.zeros((4,1, nEffSizes, nSampSizes)), axis=1)                
                storeVar[3][i] = byStruct[stats[i]]
            
        output.append(storeVar)
    print '| \n'
    try:        
        return output
    except:        
        print 'error occurs when returning output in parallel'

if __name__=="__main__":
    PCalc_2Group(data, EffectSizes, SampSizes, SignThreshold, nSimSamp, nRepeat)			# run the main function
"""