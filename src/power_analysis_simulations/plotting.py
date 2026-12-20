import numpy as np

from power_analysis_simulations.scoring import metric_interval

"""
Plots of the results of power_analysis. These require the matplotlib package.
"""

# Define a labeling convention
metric_label = {'True Positive Rate': 'Power', 'False Positive Rate': 'False Positive Rate',
                'True Negative Rate': 'True Negative Rate', 'False Negative Rate': 'False Negative Rate',
                'Positive Predictive Value': 'Positive Predictive Value',
                'Negative Predictive Value': 'Negative Predictive Value',
                'False Discovery Rate': 'False Discovery Rate', 'False Omission Rate': 'False Omission Rate',
                'Accuracy': 'Accuracy', 'F1': 'F1',
                # models of a continuous outcome
                'Model Significant': 'Power (model)', 'Q2': 'Q2 (test set)', 'R2': 'R2',
                'Correlation': 'Correlation (test set)'}

# Light to dark ramp of a single hue, for values between 0 and 1
_sequential_colors = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
_text_color = '#333333'


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("The plots require the matplotlib package, which is not installed") from error
    return plt


def _colormap(cmap):
    if cmap is not None:
        return cmap
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('power', _sequential_colors)


def _select_results(results, plot_multiple_testing):
    """Results of a variable (or signature), before or after the multiple testing correction."""
    if plot_multiple_testing:
        if 'Adjusted' not in results:
            raise ValueError("These results have no multiple testing correction. Use the "
                             "multiple_testing_correction argument (ANOVA model only) in power_analysis")
        return results['Adjusted']
    return results


def _mean_metric(results, metric):
    if metric not in metric_label:
        raise ValueError("metric argument not supported")
    # mean over the repeats
    return np.nanmean(results[metric], axis=2)


def _index_of(values, value, name):
    index = np.flatnonzero(np.isclose(np.asarray(values, dtype=float), value))
    if index.size == 0:
        raise ValueError("{0} {1} is not in the results".format(name, value))
    return int(index[0])


def plot_metric_heatmap(analysis_output, which_var=0, metric='True Positive Rate', plot_multiple_testing=False,
                        interpolation='none', contour_level=0.8, cmap=None, ax=None, show_interval=False,
                        level=0.95):
    """

    Heatmap of a metric (mean of the repeats) for each combination of effect size and sample size, for one of
    the variables or signatures calculated.

    :param list analysis_output: Output of power_analysis.
    :param int which_var: Position, in the output, of the variable or signature to plot.
    :param str metric: Metric to plot. See scoring.score_metrics.
    :param bool plot_multiple_testing: Plot the results after the multiple testing correction.
    :param str interpolation: Interpolation of the image (see matplotlib imshow). 'none' shows one cell for each
    combination which was calculated.
    :param float contour_level: Draw a line at this value of the metric. None for no line.
    :param cmap: matplotlib colormap. By default, light (0) to dark (1) blue.
    :param ax: matplotlib axes to plot on. By default, a new figure.
    :param bool show_interval: Write in each cell the mean and its confidence interval (see
    scoring.metric_interval), which shows how precise the estimate is with the number of repeats used.
    :param float level: Confidence level of the interval.
    :return: matplotlib axes
    """
    plt = _pyplot()
    results = _select_results(analysis_output[which_var], plot_multiple_testing)
    means_metric = _mean_metric(results, metric)
    effect_size, sample_size = results['Effect Size'], results['Sample Size']

    if ax is None:
        fig, ax = plt.subplots()
    heatmap = ax.imshow(means_metric, interpolation=interpolation, cmap=_colormap(cmap), vmin=0, vmax=1,
                        aspect='auto', origin='lower')
    draw_contour = contour_level is not None and min(means_metric.shape) > 1 \
        and np.nanmin(means_metric) < contour_level < np.nanmax(means_metric)
    if draw_contour:
        # white under the line, so that it is visible over any colour
        ax.contour(means_metric, np.array([contour_level]), linewidths=4, colors='white')
        ax.contour(means_metric, np.array([contour_level]), linewidths=2, colors=_text_color)

    if show_interval:
        interval = metric_interval(analysis_output, metric, which_var=which_var, level=level,
                                   multiple_testing=plot_multiple_testing)
        for row in range(means_metric.shape[0]):
            for column in range(means_metric.shape[1]):
                label = '{0:.2f}\n{1:.2f}\u2013{2:.2f}'.format(means_metric[row, column], interval['lower'][row, column],
                                                           interval['upper'][row, column])
                # light text over the dark half of the colour scale
                ax.text(column, row, label, ha='center', va='center', fontsize=7, linespacing=1.3,
                        color='white' if means_metric[row, column] > 0.55 else _text_color)

    ax.set_xticks(np.arange(len(sample_size)))
    ax.set_yticks(np.arange(len(effect_size)))
    ax.set_xticklabels(['{0:g}'.format(value) for value in sample_size])
    ax.set_yticklabels(['{0:g}'.format(value) for value in effect_size])
    ax.set_ylabel('Effect Size')
    ax.set_xlabel('Sample Size')
    cbar = ax.figure.colorbar(heatmap, ax=ax)
    cbar.set_label(metric_label[metric])
    if draw_contour:
        # mark the value of the contour line in the colour scale
        cbar.ax.axhline(contour_level, color='white', linewidth=4)
        cbar.ax.axhline(contour_level, color=_text_color, linewidth=2)

    return ax


def plot_metric_spectrum(analysis_output, ref_spectrum, xvar, metric='True Positive Rate',
                         plot_multiple_testing=False, effect_size=None, sample_size=None, cmap=None, ax=None):
    """

    Plot of a reference spectrum (or profile), where the colour of each variable is the value of a metric (mean
    of the repeats) for that variable. Requires the output of power_analysis for every variable, in order.

    :param list analysis_output: Output of power_analysis, with one element per variable.
    :param numpy.ndarray ref_spectrum: Value to plot for each variable (for example, the median spectrum).
    :param numpy.ndarray xvar: Position of each variable in the x axis (for example, the chemical shift).
    :param str metric: Metric to plot. See scoring.score_metrics.
    :param bool plot_multiple_testing: Plot the results after the multiple testing correction.
    :param float effect_size: Effect size to plot. Required if more than one was calculated.
    :param float sample_size: Sample size to plot. Required if more than one was calculated.
    :param cmap: matplotlib colormap. By default, light (0) to dark (1) blue.
    :param ax: matplotlib axes to plot on. By default, a new figure.
    :return: matplotlib axes
    """
    plt = _pyplot()
    from matplotlib.collections import LineCollection

    xvar, ref_spectrum = np.asarray(xvar, dtype=float), np.asarray(ref_spectrum, dtype=float)
    if not len(analysis_output) == xvar.size == ref_spectrum.size:
        raise ValueError("analysis_output, ref_spectrum and xvar must have one element per variable")

    first = _select_results(analysis_output[0], plot_multiple_testing)
    if effect_size is None and len(first['Effect Size']) > 1:
        raise ValueError("More than one effect size was calculated: choose one with the effect_size argument")
    if sample_size is None and len(first['Sample Size']) > 1:
        raise ValueError("More than one sample size was calculated: choose one with the sample_size argument")
    eff_idx = 0 if effect_size is None else _index_of(first['Effect Size'], effect_size, 'Effect size')
    ssize_idx = 0 if sample_size is None else _index_of(first['Sample Size'], sample_size, 'Sample size')

    metric_value = np.array([_mean_metric(_select_results(results, plot_multiple_testing), metric)[eff_idx, ssize_idx]
                             for results in analysis_output])

    points = np.array([xvar, ref_spectrum]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    if ax is None:
        fig, ax = plt.subplots()
    lc = LineCollection(segments, cmap=_colormap(cmap), norm=plt.Normalize(0, 1), linewidths=2)
    # the colour of each segment of the line is the mean of the values of the 2 variables it joins
    lc.set_array((metric_value[:-1] + metric_value[1:]) / 2)
    line = ax.add_collection(lc)
    ax.set_xlim(np.nanmin(xvar), np.nanmax(xvar))
    margin = 0.05 * (np.nanmax(ref_spectrum) - np.nanmin(ref_spectrum))
    ax.set_ylim(np.nanmin(ref_spectrum) - margin, np.nanmax(ref_spectrum) + margin)
    cbar = ax.figure.colorbar(line, ax=ax)
    cbar.set_label(metric_label[metric])
    ax.set_ylabel('Intensity (a.u.)')
    ax.set_xlabel('Metabolic Variable')

    return ax


def plot_metric_curve(analysis_output, metric='True Positive Rate', plot_multiple_testing=False,
                      fixed_effect_size=None, fixed_sample_size=None, sd=2, ax=None, interval='confidence',
                      level=0.95):
    """

    Curve of a metric against the sample size (for a fixed effect size) or against the effect size (for a fixed
    sample size). The line is the mean over all the variables (or signatures) in the output and over the
    repeats. The band is, by default, the confidence interval of that mean: how precise the estimate is with
    the number of repeats used (see scoring.metric_interval).

    :param list analysis_output: Output of power_analysis.
    :param str metric: Metric to plot. See scoring.score_metrics.
    :param bool plot_multiple_testing: Plot the results after the multiple testing correction.
    :param float fixed_effect_size: Effect size to plot, for a curve against the sample size.
    :param float fixed_sample_size: Sample size to plot, for a curve against the effect size.
    :param float sd: With interval='sd', width of the band, in standard deviations between repeats (mean of
    the variables), to each side of the line.
    :param ax: matplotlib axes to plot on. By default, a new figure.
    :param str interval: The band. 'confidence' (default) for the confidence interval of the mean, 'sd' for
    the variation between single repeats (see sd), or None for no band.
    :param float level: Confidence level of the 'confidence' band.
    :return: matplotlib axes
    """
    plt = _pyplot()
    if (fixed_effect_size is None) == (fixed_sample_size is None):
        raise ValueError("Use one of fixed_effect_size or fixed_sample_size")
    if metric not in metric_label:
        raise ValueError("metric argument not supported")

    selected = [_select_results(results, plot_multiple_testing) for results in analysis_output]
    # (variables, effect sizes, sample sizes, repeats)
    values = np.array([results[metric] for results in selected])
    if fixed_effect_size is not None:
        values = values[:, _index_of(selected[0]['Effect Size'], fixed_effect_size, 'Effect size'), :, :]
        x, x_label = selected[0]['Sample Size'], 'Sample Size'
        title = 'Effect size {0:g}'.format(fixed_effect_size)
    else:
        values = values[:, :, _index_of(selected[0]['Sample Size'], fixed_sample_size, 'Sample size'), :]
        x, x_label = selected[0]['Effect Size'], 'Effect Size'
        title = 'Sample size {0:g}'.format(fixed_sample_size)

    y = np.nanmean(values, axis=(0, 2))
    if ax is None:
        fig, ax = plt.subplots()
    color = _sequential_colors[4]
    if interval not in ('confidence', 'sd', None):
        raise ValueError("interval must be 'confidence', 'sd' or None")
    if interval == 'confidence':
        limits = metric_interval(analysis_output, metric, level=level, multiple_testing=plot_multiple_testing)
        if fixed_effect_size is not None:
            index = _index_of(selected[0]['Effect Size'], fixed_effect_size, 'Effect size')
            lower, upper = limits['lower'][index, :], limits['upper'][index, :]
        else:
            index = _index_of(selected[0]['Sample Size'], fixed_sample_size, 'Sample size')
            lower, upper = limits['lower'][:, index], limits['upper'][:, index]
        ax.fill_between(x, lower, upper, color=color, alpha=0.2, linewidth=0)
    elif interval == 'sd' and sd is not None:
        y_err = sd * np.nanmean(np.nanstd(values, axis=2), axis=0)
        ax.fill_between(x, np.clip(y - y_err, 0, 1), np.clip(y + y_err, 0, 1), color=color, alpha=0.2, linewidth=0)
    ax.plot(x, y, color=color, linewidth=2, marker='o', markersize=5)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(x_label)
    ax.set_ylabel(metric_label[metric])
    ax.set_title(title, fontsize=10, color=_text_color)
    ax.grid(True, color='#dddddd', linewidth=0.8)
    ax.set_axisbelow(True)

    return ax
