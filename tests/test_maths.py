import numpy as np
import pytest
import scipy.stats as scistats

from power_analysis_simulations.simulation.zero_inflated import (_fit_positive_part, _inverse_glog,
                                                                 _moments_above_zero, _probability_below_zero)
from power_analysis_simulations.workers import (anova_oneway_simulation, linear_regression_simulation,
                                                linear_regression_multivariate_simulation)


def _exact_power(effect, per_group, alpha=0.05):
    """Power of the t test of 2 groups (the same as the one-way ANOVA of 2 groups)."""
    dof = 2 * per_group - 2
    critical = scistats.t.ppf(1 - alpha / 2, dof)
    noncentrality = effect * np.sqrt(per_group / 2)
    return scistats.nct.sf(critical, dof, noncentrality) + scistats.nct.cdf(-critical, dof, noncentrality)


@pytest.mark.parametrize('per_group, effect', [(5, 1.2), (10, 0.9), (40, 0.5)])
def test_anova_power_is_exact_with_small_samples(per_group, effect):
    # The effect is in standard deviations of the population. Standardizing with the standard deviation of the
    # few samples drawn gives a power which is too low (0.29 in place of 0.39 with 5 samples per group)
    pool = np.random.default_rng(0).normal(3, 2, size=(20000, 2))
    results = anova_oneway_simulation(pool, 0, [effect], [per_group], n_repeats=4000,
                                      modification_type='specified', random_state=1)
    assert results['True Positive Rate'].mean() == pytest.approx(_exact_power(effect, per_group), abs=0.025)


def test_linear_regression_power_with_small_samples():
    pool = np.random.default_rng(1).normal(size=(20000, 2))
    results = linear_regression_simulation(pool, 0, [0.6], [12], n_repeats=4000, modification_type='specified',
                                           random_state=1)
    # test of a slope with a fixed (standardized) outcome: noncentral t
    dof, noncentrality = 10, 0.6 / np.sqrt(1 - 0.36) * np.sqrt(12)
    critical = scistats.t.ppf(0.975, dof)
    exact = scistats.nct.sf(critical, dof, noncentrality) + scistats.nct.cdf(-critical, dof, noncentrality)
    assert results['True Positive Rate'].mean() == pytest.approx(exact, abs=0.025)


@pytest.fixture(scope='module')
def anticorrelated_pool():
    """Variables 0-2 follow a common factor, 3-5 its opposite, and the others are independent."""
    rng = np.random.default_rng(2)
    n_samples = 4000
    common = rng.normal(size=(n_samples, 1))
    data = rng.normal(size=(n_samples, 12))
    data[:, :3] = common + 0.3 * rng.normal(size=(n_samples, 3))
    data[:, 3:6] = -common + 0.3 * rng.normal(size=(n_samples, 3))
    return data, np.corrcoef(data, rowvar=False)[:, 0]


def test_correlated_variables_change_in_the_direction_of_their_correlation(anticorrelated_pool, monkeypatch):
    import power_analysis_simulations.workers as workers
    data, weight = anticorrelated_pool
    shifts = []
    original = workers.effect_cohen_d

    def spy(x, effect_size, **kwargs):
        shifts.append((np.array(effect_size), kwargs['which_vars'].copy()))
        return original(x, effect_size, **kwargs)

    monkeypatch.setattr(workers, 'effect_cohen_d', spy)
    anova_oneway_simulation(data, 0, [0.5], [20], n_repeats=1, weight=weight, random_state=0)
    shift, modified = shifts[0]
    assert np.array_equal(np.flatnonzero(modified), np.arange(6))
    # the same size, in standard deviations of the whole data, and the opposite direction when anti-correlated
    assert shift == pytest.approx(0.5 * data[:, :6].std(axis=0) * [1, 1, 1, -1, -1, -1])

    # a variable requested always changes in the direction of the effect, whatever its weight
    shifts.clear()
    anova_oneway_simulation(data, np.array([0, 3]), [0.5], [20], n_repeats=1, weight=weight, random_state=0)
    assert np.all(shifts[0][0][[0, 3]] > 0) and np.all(shifts[0][0][[4, 5]] < 0)

    # without correlation between the changes and the data, 'specified' is never signed
    shifts.clear()
    anova_oneway_simulation(data, 3, [0.5], [20], n_repeats=1, weight=weight, modification_type='specified',
                            random_state=0)
    assert np.all(shifts[0][0] > 0)


def test_plsda_effect_follows_the_correlation(anticorrelated_pool):
    pytest.importorskip('pyChemometrics')
    from power_analysis_simulations.workers import plsda_simulation
    data, weight = anticorrelated_pool
    arguments = dict(n_repeats=60, n_components=2, random_state=1)
    mixed = plsda_simulation(data, 0, [0.3], [30], weight=weight, **arguments)
    # the same data with the anti-correlated variables reversed: every correlation is positive
    reversed_data = data.copy()
    reversed_data[:, 3:6] *= -1
    positive = plsda_simulation(reversed_data, 0, [0.3], [30],
                                weight=np.corrcoef(reversed_data, rowvar=False)[:, 0], **arguments)
    # the 2 are the same problem. Changing anti-correlated variables in the same direction was much easier
    assert mixed['Accuracy'].mean() == pytest.approx(positive['Accuracy'].mean(), abs=0.04)


def test_multivariate_regression_correlation_direction(anticorrelated_pool):
    data, weight = anticorrelated_pool
    # with opposite signs the variables add up to a signal; with the same sign they would cancel out
    results = linear_regression_multivariate_simulation(data, 0, [0.5], [80], n_repeats=30, weight=weight,
                                                        modification_type='correlation', random_state=0)
    assert results['Model Significant'].mean() == 1.0
    assert results['R2'].mean() == pytest.approx(0.5, abs=0.12)


@pytest.mark.parametrize('lam, mu, sigma', [(4.0, 1.0, 1.0), (1.0, 0.5, 0.8), (0.01, 1.0, 1.0)])
def test_zero_inflated_moments_above_zero(lam, mu, sigma):
    values = _inverse_glog(np.random.default_rng(0).normal(mu, sigma, 2000000), lam)
    values = values[values > 0]
    mean, variance = _moments_above_zero(lam, mu, sigma)
    assert mean == pytest.approx(values.mean(), rel=0.01)
    assert np.sqrt(variance) == pytest.approx(values.std(), rel=0.01)


def test_zero_inflated_fit_matches_the_moments_of_the_part_above_zero():
    # values for which the fitted distribution has a part below 0, which is not used to simulate
    rng = np.random.default_rng(3)
    values = np.abs(rng.normal(1.0, 1.0, 400)) + 0.01
    lam, mu, sigma = _fit_positive_part(values)
    assert lam > 0 and _probability_below_zero(lam, mu, sigma) > 0.01
    mean, variance = _moments_above_zero(lam, mu, sigma)
    assert mean == pytest.approx(values.mean(), rel=1e-4)
    assert np.sqrt(variance) == pytest.approx(values.std(), rel=1e-4)


@pytest.mark.parametrize('scale, shift', [(1, 0), (1e-4, 0), (1, 1e7), (1e3, -5e8)])
def test_oneway_anova_pvalues_match_scipy(scale, shift):
    import warnings
    from power_analysis_simulations.regression import oneway_anova_pvalues
    rng = np.random.default_rng(0)
    data = rng.normal(size=(40, 300)) * scale + shift
    data[:15, :40] += scale
    data[:, 7] = shift + 1                      # constant
    data[:15, 9], data[15:, 9] = 3, 4           # constant inside each group
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        expected = scistats.f_oneway(data[:15], data[15:])[1]
    pvalues = oneway_anova_pvalues(data, 15)
    defined = np.isfinite(expected)
    assert pvalues[defined] == pytest.approx(expected[defined], rel=1e-9, abs=1e-300)
    assert np.isnan(pvalues[7]) and pvalues[9] == 0
    assert oneway_anova_pvalues(data[:, 0], 15)[0] == pytest.approx(expected[0])
    with pytest.raises(ValueError):
        oneway_anova_pvalues(data, 40)


def test_simulation_models_are_the_same_in_parallel(monkeypatch):
    import power_analysis_simulations.simulation.zero_inflated as zero_inflated
    from power_analysis_simulations import simulateKDECopula, simulateZeroInflated
    rng = np.random.default_rng(1)
    data = np.exp(rng.normal(size=(60, 30)) + rng.normal(size=(60, 1)))
    data[rng.random(data.shape) < 0.15] = 0
    kde = simulateKDECopula(data, 'Estimate', 50, random_state=0)[0]
    assert np.array_equal(kde, simulateKDECopula(data, 'Estimate', 50, random_state=0, n_jobs=3)[0])

    serial = simulateZeroInflated(data, 'Estimate', 50, random_state=0)[0]
    # use other processes also with the few pairs of variables of this data
    monkeypatch.setattr(zero_inflated, '_min_pairs_for_processes', 0)
    assert np.array_equal(serial, simulateZeroInflated(data, 'Estimate', 50, random_state=0, n_jobs=2)[0])


def test_kde_copula_correlation_of_variables_with_zeros():
    from power_analysis_simulations.simulation.kde_copula import fitKDECopula, sampleKDECopula
    from power_analysis_simulations.simulation.zero_inflated import sampleZeroInflated
    truth = {'zero_probability': np.array([0.3, 0.5, 0.0]), 'lam': np.full(3, 0.5), 'mu': np.ones(3),
             'sigma': np.full(3, 0.8), 'copula': 'gaussian', 'df': None,
             'correlation': np.array([[1, 0.8, 0.6], [0.8, 1, 0.5], [0.6, 0.5, 1]])}
    pairs = ([0, 0, 1], [1, 2, 2])
    censored, ranks = [], []
    for seed in range(15):
        data = sampleZeroInflated(truth, 300, seed)
        censored.append(fitKDECopula(data)['correlation'][pairs])
        ranks.append(fitKDECopula(data, censored_zeros=False)['correlation'][pairs])
    # the correlation of the ranks is too weak when a variable has many tied zeros
    assert np.mean(censored, axis=0) == pytest.approx([0.8, 0.6, 0.5], abs=0.03)
    assert np.all(np.mean(ranks, axis=0) < np.mean(censored, axis=0) - 0.015)

    # the model is still a valid one to simulate from, with any estimator of the correlation
    data = sampleZeroInflated(truth, 300, 0)
    for covtype in ('Estimate', 'ShrinkageOAS', 'Diagonal'):
        model = fitKDECopula(data, covtype)
        assert np.allclose(np.diag(model['correlation']), 1)
        assert np.linalg.eigvalsh(model['correlation']).min() > -1e-8
        simulated = sampleKDECopula(model, 20000, 1)
        assert (simulated == 0).mean(axis=0) == pytest.approx((data == 0).mean(axis=0), abs=0.015)
    # without zeros, the option makes no difference
    positive = data[:, [2]] * np.array([[1.0, 2.0]]) + np.random.default_rng(0).random((300, 2))
    assert np.array_equal(fitKDECopula(positive)['correlation'],
                          fitKDECopula(positive, censored_zeros=False)['correlation'])


def test_metric_interval():
    from power_analysis_simulations import metric_interval
    rng = np.random.default_rng(0)
    # one variable, 0 or 1 in each repeat: Wilson score interval of a proportion
    hits = np.zeros((1, 2, 20))
    hits[0, 0, :16] = 1         # 16 of 20
    hits[0, 1, :] = 1           # 20 of 20
    results = {'True Positive Rate': hits, 'Effect Size': np.array([0.5]), 'Sample Size': np.array([10, 20])}
    interval = metric_interval([results])
    assert interval['mean'][0] == pytest.approx([0.8, 1.0])
    assert interval['lower'][0, 0] == pytest.approx(0.5840, abs=1e-3)
    assert interval['upper'][0, 0] == pytest.approx(0.9193, abs=1e-3)
    # all the repeats the same: the interval is not empty
    assert interval['lower'][0, 1] == pytest.approx(0.8389, abs=1e-3) and interval['upper'][0, 1] == 1
    assert interval['standard_error'][0, 0] == pytest.approx(np.sqrt(0.8 * 0.2 / 20))
    assert interval['n_repeats'] == 20 and interval['level'] == 0.95
    # a dictionary of results is accepted, and a higher level is a wider interval
    wide = metric_interval(results, level=0.99)
    assert wide['lower'][0, 0] < interval['lower'][0, 0] and wide['upper'][0, 0] > interval['upper'][0, 0]

    # values which are not 0 or 1: t interval of the mean of the repeats
    values = rng.normal(0.4, 0.1, size=(1, 1, 12))
    interval = metric_interval({'Q2': values, 'Effect Size': np.array([0.5]), 'Sample Size': np.array([30])},
                               metric='Q2')
    standard_error = values.std(ddof=1) / np.sqrt(12)
    assert interval['standard_error'][0, 0] == pytest.approx(standard_error)
    assert interval['upper'][0, 0] - interval['mean'][0, 0] == pytest.approx(
        scistats.t.ppf(0.975, 11) * standard_error)

    # several variables: more precise than one, and the interval covers the true mean at about its level
    covered = 0
    for _ in range(300):
        output = [{'Accuracy': rng.binomial(10, probability, size=(1, 1, 8)) / 10, 'Effect Size': [0.5],
                   'Sample Size': [30]} for probability in (0.5, 0.6, 0.7, 0.8)]
        interval = metric_interval(output, metric='Accuracy')
        covered += interval['lower'][0, 0] <= 0.65 <= interval['upper'][0, 0]
    assert covered / 300 == pytest.approx(0.95, abs=0.04)
    single = metric_interval(output, metric='Accuracy', which_var=0)
    assert single['standard_error'][0, 0] > interval['standard_error'][0, 0]

    with pytest.raises(ValueError):
        metric_interval(output, metric='F1')
    with pytest.raises(ValueError):
        metric_interval(output, metric='Accuracy', multiple_testing=True)
    with pytest.raises(ValueError):
        metric_interval(output, metric='Accuracy', level=1.5)


def test_plots_show_the_interval():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from power_analysis_simulations import plot_metric_curve, plot_metric_heatmap
    pool = np.random.default_rng(0).normal(size=(2000, 4))
    output = [anova_oneway_simulation(pool, var, [0.2, 0.6], [15, 40, 80], n_repeats=12,
                                      modification_type='specified', random_state=var) for var in range(2)]
    ax = plot_metric_heatmap(output, show_interval=True)
    assert len(ax.texts) == 6
    for interval, bands in (('confidence', 1), ('sd', 1), (None, 0)):
        ax = plot_metric_curve(output, fixed_effect_size=0.6, interval=interval)
        assert len(ax.collections) == bands
    with pytest.raises(ValueError):
        plot_metric_curve(output, fixed_effect_size=0.6, interval='other')
    plt.close('all')
