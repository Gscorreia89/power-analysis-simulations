from numbers import Real

import numpy as np
from scipy.stats import false_discovery_control

score_metrics = ['True Positive Rate', 'False Positive Rate', 'True Negative Rate', 'False Negative Rate',
                 'Positive Predictive Value', 'Negative Predictive Value', 'False Discovery Rate',
                 'False Omission Rate', 'Accuracy', 'F1']


def _safe_ratio(numerator, denominator):
    """Ratio which is defined as 0 when the denominator is 0 (for example, the PPV when there are no hits)."""
    return float(numerator / denominator) if denominator > 0 else 0.0


def _collapse_weights(weight_vector, n_vars):
    """
    Reduce a weight vector or matrix to one absolute weight per variable.
    For a matrix (for example, the correlation of every variable with each of the modified variables),
    the maximum absolute value found for each variable is used.
    """
    weights = np.abs(np.asarray(weight_vector, dtype=float))
    if weights.ndim == 1:
        if weights.size != n_vars:
            raise ValueError("weight_vector must have one entry per variable")
        return weights
    if weights.ndim == 2 and weights.shape[0] == n_vars:
        return weights.max(axis=1)
    if weights.ndim == 2 and weights.shape[1] == n_vars:
        return weights.max(axis=0)
    raise ValueError("weight_vector must have one row or one column per variable")


def score_confusionmetrics(result_vector, expected_hits, weight_vector=None, alpha=0.05, weighting_scheme=None):
    """

    Function that calculates performance metrics from an analysis.
    The statistics calculated are True Positive Rate (TPR), True Negative Rate (TNR),
    False Positive Rate (FPR), False Negative Rate (FNR), Positive predictive Value (PPV),
    Negative Predictive Value (NPV), False Discovery Rate (FDR), False Omission rate (FOR), Accuracy and F1 Score.

    A ratio whose denominator is 0 (for example, the PPV and FDR when nothing is significant) is reported as 0.

    :param numpy.ndarray result_vector: Vector with the test statistic (p-value) for each variable.
    :param numpy.ndarray expected_hits: Vector of 0/1 or Boolean values. 1/True marks which variables are expected
    as hits, 0/False as non-hits.
    :param numpy.ndarray weight_vector: Weights (usually pearson correlation) for each variable. Either a vector
    with one entry per variable, or a matrix with one row (or column) per variable, in which case the maximum
    absolute value for each variable is used.
    :param float alpha: Significance threshold or cutoff for the result_vector, to calculate positives and negatives.
    :param None, str or float weighting_scheme: How to use weight_vector. If None, it is ignored. If 'Weight',
    each variable counts in proportion to its absolute weight. If a number, every variable with an absolute
    weight >= that number is also considered an expected hit.
    :return: Dictionary with calculated statistics.
    :rtype: dict
    """

    result_vector = np.asarray(result_vector)
    expected_hits = np.asarray(expected_hits).astype(bool)
    if result_vector.shape != expected_hits.shape:
        raise ValueError("result_vector and expected_hits must have the same shape")

    counts = np.ones(expected_hits.shape, dtype=float)

    if weighting_scheme is not None:
        if weight_vector is None:
            raise ValueError("weight_vector is required when a weighting_scheme is requested")
        weights = _collapse_weights(weight_vector, expected_hits.size)
        if isinstance(weighting_scheme, str):
            if weighting_scheme != 'Weight':
                raise ValueError("weighting_scheme argument not supported")
            counts = weights
        elif isinstance(weighting_scheme, Real) and not isinstance(weighting_scheme, bool):
            # Variables associated strongly enough with the expected hits are also expected to be found
            expected_hits = expected_hits | (weights >= weighting_scheme)
        else:
            raise ValueError("weighting_scheme argument not supported")

    # everything which exceeds threshold... (a NaN result is never a hit)
    hits = result_vector < alpha
    non_hits = ~hits

    # true and false positives and negatives, calculated from expected hits
    tp = counts[hits & expected_hits].sum()
    fp = counts[hits & ~expected_hits].sum()
    fn = counts[non_hits & expected_hits].sum()
    tn = counts[non_hits & ~expected_hits].sum()

    return _confusion_scores(tp, fp, fn, tn)


def _confusion_scores(tp, fp, fn, tn):
    """Dictionary with all the metrics calculated from the counts of a confusion matrix."""
    return {'True Positive Rate': _safe_ratio(tp, tp + fn),
            'False Positive Rate': _safe_ratio(fp, fp + tn),
            'True Negative Rate': _safe_ratio(tn, fp + tn),
            'False Negative Rate': _safe_ratio(fn, tp + fn),
            'Positive Predictive Value': _safe_ratio(tp, tp + fp),
            'Negative Predictive Value': _safe_ratio(tn, tn + fn),
            'False Discovery Rate': _safe_ratio(fp, tp + fp),
            'False Omission Rate': _safe_ratio(fn, tn + fn),
            'Accuracy': _safe_ratio(tp + tn, tp + fp + tn + fn),
            'F1': _safe_ratio(2 * tp, 2 * tp + fp + fn)}


def score_classification_metrics(classification_results, true_label, weight_vector=None, positive_class=1):
    """

    Function that calculates performance metrics from the predictions of a classifier. The same metrics as in
    score_confusionmetrics are calculated, but here each sample (and not each variable) is a true or false
    positive or negative. The True Positive Rate is the proportion of the samples of the positive class which
    are classified correctly (sensitivity), and the True Negative Rate the same for the other samples
    (specificity).

    :param numpy.ndarray classification_results: Vector with the class predicted for each sample.
    :param numpy.ndarray true_label: Vector with the true class of each sample.
    :param numpy.ndarray weight_vector: Weight of each sample. By default, all the samples count the same.
    :param positive_class: Label of the positive class. All the other labels are the negative class.
    :return: Dictionary with calculated statistics.
    :rtype: dict
    """
    classification_results = np.asarray(classification_results).ravel()
    true_label = np.asarray(true_label).ravel()
    if classification_results.shape != true_label.shape:
        raise ValueError("classification_results and true_label must have the same shape")

    counts = np.ones(true_label.shape, dtype=float)
    if weight_vector is not None:
        counts = np.abs(np.asarray(weight_vector, dtype=float)).ravel()
        if counts.shape != true_label.shape:
            raise ValueError("weight_vector must have one entry per sample")

    predicted_positive = classification_results == positive_class
    is_positive = true_label == positive_class

    return _confusion_scores(tp=counts[predicted_positive & is_positive].sum(),
                             fp=counts[predicted_positive & ~is_positive].sum(),
                             fn=counts[~predicted_positive & is_positive].sum(),
                             tn=counts[~predicted_positive & ~is_positive].sum())


multiple_testing_methods = ('bonferroni', 'fdr_bh', 'fdr_by')


def adjust_pvalues(pvalues, method='fdr_by'):
    """

    Adjust a vector of p-values for multiple testing.

    :param numpy.ndarray pvalues: Vector of p-values. A NaN (test which could not be calculated) is counted as
    a test with a p-value of 1.
    :param str method: 'bonferroni', 'fdr_bh' (Benjamini-Hochberg false discovery rate) or 'fdr_by'
    (Benjamini-Yekutieli false discovery rate, valid with any dependence between the tests).
    :return: Vector of adjusted p-values.
    :rtype: numpy.ndarray
    """
    if method not in multiple_testing_methods:
        raise ValueError("Multiple testing correction method not supported")
    pvalues = np.where(np.isnan(pvalues), 1.0, np.asarray(pvalues, dtype=float))
    if method == 'bonferroni':
        return np.minimum(pvalues * pvalues.size, 1.0)
    return false_discovery_control(pvalues, method='bh' if method == 'fdr_bh' else 'by')


# Metrics which are proportions, between 0 and 1
_bounded_metrics = set(score_metrics) | {'Model Significant'}


def metric_interval(analysis_output, metric='True Positive Rate', which_var=None, level=0.95,
                    multiple_testing=False):
    """

    Mean of a metric and its confidence interval, for each combination of effect size and sample size. The
    metrics are estimated from a limited number of Monte Carlo repeats, and the interval shows how precise the
    estimate is: it narrows with the square root of the number of repeats.

    When every repeat is 0 or 1 (for example the power for a single variable, or 'Model Significant'), the mean
    is a proportion and the Wilson score interval is used, which is also valid when all the repeats are the
    same. Otherwise the interval is the mean +- t * standard error, where the standard error is calculated
    from the variation between the repeats of each variable.

    :param analysis_output: Output of power_analysis (a list), or the results dictionary of a worker.
    :param str metric: Name of the metric, for example 'True Positive Rate' (the power).
    :param int which_var: Position, in the output, of the variable or signature. By default (None), the mean
    of all the variables or signatures in the output.
    :param float level: Confidence level.
    :param bool multiple_testing: Use the results after the multiple testing correction.
    :return: Dictionary with 'mean', 'lower', 'upper' and 'standard_error', each of shape (number of effect
    sizes, number of sample sizes), and with 'n_repeats', 'level', 'Effect Size' and 'Sample Size'.
    :rtype: dict
    """
    from scipy.stats import norm, t as student_t

    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if isinstance(analysis_output, dict):
        analysis_output = [analysis_output]
    selected = list(analysis_output) if which_var is None else [analysis_output[which_var]]
    if multiple_testing:
        if any('Adjusted' not in results for results in selected):
            raise ValueError("These results have no multiple testing correction")
        selected = [results['Adjusted'] for results in selected]
    if any(metric not in results for results in selected):
        raise ValueError("metric is not in the results")

    # (variables, effect sizes, sample sizes, repeats)
    values = np.array([results[metric] for results in selected], dtype=float)
    n_vars, n_repeats = values.shape[0], values.shape[3]
    n_values = n_vars * n_repeats
    mean = values.mean(axis=(0, 3))

    if np.all((values == 0) | (values == 1)):
        # Wilson score interval of a proportion
        z = norm.ppf(0.5 + level / 2)
        centre = (mean + z ** 2 / (2 * n_values)) / (1 + z ** 2 / n_values)
        half_width = z * np.sqrt(mean * (1 - mean) / n_values + z ** 2 / (4 * n_values ** 2)) / (1 + z ** 2 / n_values)
        standard_error = np.sqrt(mean * (1 - mean) / n_values)
        lower, upper = centre - half_width, centre + half_width
    elif n_repeats < 2:
        standard_error = np.full(mean.shape, np.nan)
        lower, upper = standard_error.copy(), standard_error.copy()
    else:
        # the repeats of each variable are independent estimates of the value of that variable
        within_variance = values.var(axis=3, ddof=1).mean(axis=0)
        standard_error = np.sqrt(within_variance / n_values)
        half_width = student_t.ppf(0.5 + level / 2, n_vars * (n_repeats - 1)) * standard_error
        lower, upper = mean - half_width, mean + half_width

    if metric in _bounded_metrics:
        lower, upper = np.clip(lower, 0, 1), np.clip(upper, 0, 1)

    return {'mean': mean, 'lower': lower, 'upper': upper, 'standard_error': standard_error,
            'n_repeats': n_repeats, 'level': level, 'Effect Size': selected[0]['Effect Size'],
            'Sample Size': selected[0]['Sample Size']}
