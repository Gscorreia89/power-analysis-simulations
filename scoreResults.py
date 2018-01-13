import sys
import numpy as np

score_metrics = ['True Positive Rate', 'False Positive Rate', 'True Negative Rate', 'False Negative Rate',
           'Positive Predictive Value', 'Negative Predictive Value', 'False Discovery Rate', 'False Omission Rate',
           'Accuracy', 'F1']


def score_confusionmetrics(result_vector, expected_hits, weight_vector, alpha=0.05, weighting_scheme=1):
    """

    Function that calculates performance metrics from an analysis.
    The statistics calculated are True Positive Rate (TPR), True Negative Rate (TNR),
    False Positive Rate (FPR), False Negative Rate (FNR), Positive predictive Value (PPV),
    Negative Predictive Value (NPV), False Discovery Rate (FDR), False Omission rate (FOR), Accuracy and F1 Score.

    Different weighting schemes are possible.
    :param numpy.ndarray result_vector: Vector with the test statistic for each variable.
    :param numpy.ndarray expected_hits: Vector of 0/1 or Boolean values. 1/True marks which variables are expected
    as hits, 0/False as non-hits.
    :param numpy.ndarray weight_vector: Weight vector (usually pearson correlation) to weight each analysis.
    :param float alpha: Significance threshold or cutoff for the result_vector, to calculate positives and negatives.
    :param float or numpy.ndarray weighting_scheme: How to weight each variable/test for the calculation of statistics.
    If float, all values of weight vector >= are considered as expected positives and everything else as
    expected negatives. If numpy.ndarray, then each analysis is multiplied by its corresponding weight
    :return: Dictionary with calculated statistics.
    :rtype: dict
    """

    try:

        # Should work for single alpha or a vector of alpha with same size as result_vector (different size)
        # everything which exceeds threshold...
        hits = result_vector < alpha
        # everything else...
        non_hits = result_vector >= alpha

        # true and false positives and negatives
        # calculated from expected hits
        tp = hits & expected_hits
        fp = hits & ~expected_hits
        fn = non_hits & expected_hits
        tn = non_hits & ~expected_hits

        # Weight the results vectors
        if weighting_scheme is 'Weight' and weight_vector.shape[0] == 1:
            tp *= np.abs(weight_vector)
            fp *= np.abs(weight_vector)
            fn *= np.abs(weight_vector)
            tn *= np.abs(weight_vector)

        elif weighting_scheme is 'Weight' and weight_vector.shape > 1:
            max_corr = np.max(np.abs(weight_vector), axis=0)
            tp *= max_corr
            fp *= max_corr
            fn *= max_corr
            tn *= max_corr

        # weight by single vector
        elif type(weighting_scheme) is float and weight_vector is not None:
            # check which parts of
            tp = tp | (abs(weight_vector) >= weighting_scheme)
            fp = fp | (abs(weight_vector) <= weighting_scheme)

            tn = tn | (abs(weight_vector) >= weighting_scheme)
            fn = fn | (abs(weight_vector) <= weighting_scheme)

        # Calculate the rates
        # True positive rate and true negative rate
        tpr = tp.sum() / (tp.sum() + fn.sum())
        tnr = tn.sum() / (tn.sum() + fp.sum())
        # false positive and negative rates
        fpr = 1 - tnr
        fnr = 1 - tpr
        # Positive predictive value and Negative predictive value
        ppv = tp.sum() / (tp.sum() + fp.sum())
        npv = tn.sum() / (fn.sum() + tn.sum())
        # False discovery and false omission rate
        fdr = 1 - ppv
        ndr = 1 - npv

        # Accuracy and F1 score
        accuracy = (tp.sum() + tn.sum()) / (fp.sum() + tp.sum() + tn.sum() + fn.sum())
        f1 = 2 * ((ppv*tpr) / (ppv + tpr))

        score_dict = {'True Positive Rate': tpr,
                      'False Positive Rate': fpr,
                      'True Negative Rate': tnr,
                      'False Negative Rate': fnr,
                      'Positive Predictive Value': ppv,
                      'Negative Predictive Value': npv,
                      'False Discovery Rate': fdr,
                      'False Omission Rate': ndr,
                      'Accuracy': accuracy,
                      'F1': f1}

        return score_dict

    except TypeError as terr:
        raise terr
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def score_type_sm(estimated_effect, expected_effects, significant=None, weight_vector=None, weighting_scheme=1):
    """

    Scoring of Type S and Type M errors in estimates.

    :param estimated_effect:
    :param expected_effects:
    :param significant:
    :param weight_vector:
    :param weighting_scheme:
    :return:
    """
    try:
        results = dict()
        type_s_error = np.sign(estimated_effect) != np.sign(expected_effects)

        type_m_error = (estimated_effect - expected_effects)

        # Proportion of type S error
        type_s_error_rate = type_s_error.sum()/type_s_error.size
        exageration_ratio = np.mean(np.abs(type_m_error), axis=0)

        return results

    except TypeError as terr:
        raise terr
    except ValueError as verr:
        raise verr
    except Exception as exp:
        raise exp


def score_bias():
    """
    Estimate bias from real effect
    :return:
    """
    return NotImplementedError


#if __name__=="__main__":
    # Run the score Results function
    #coreResults(sys.argv[1:])