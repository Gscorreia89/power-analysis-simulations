import os

import numpy as np
import pytest

from power_analysis_simulations.analysis import power_analysis
from power_analysis_simulations.workers import anova_oneway_simulation, plsda_simulation
from power_analysis_simulations.scoring import adjust_pvalues, score_classification_metrics, score_metrics

DATA_FILE = os.path.join(os.path.dirname(__file__), os.pardir, 'TutorialData.csv')


@pytest.fixture(scope='module')
def tutorial_data():
    return np.genfromtxt(DATA_FILE, delimiter=',')


def _independent_data(n_vars=30):
    return np.random.default_rng(0).normal(10, 1, size=(3000, n_vars))


def test_adjust_pvalues():
    pvalues = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, np.nan])
    m = pvalues.size
    assert np.allclose(adjust_pvalues(pvalues, 'bonferroni')[:3], [0.01, 0.08, 0.39])
    bh = adjust_pvalues(pvalues, 'fdr_bh')
    assert bh[0] == pytest.approx(0.001 * m / 1) and bh[1] == pytest.approx(0.008 * m / 2)
    # Benjamini-Yekutieli is Benjamini-Hochberg multiplied by the sum of 1/i
    assert np.allclose(adjust_pvalues(pvalues, 'fdr_by'), np.minimum(bh * np.sum(1 / np.arange(1, m + 1)), 1))
    assert adjust_pvalues(pvalues, 'fdr_by')[-1] == 1
    with pytest.raises(ValueError):
        adjust_pvalues(pvalues, 'other')


def test_score_classification_metrics():
    res = score_classification_metrics([1, 1, 0, 0, 1, 0], [1, 1, 1, 0, 0, 0])
    assert set(res) == set(score_metrics)
    assert res['True Positive Rate'] == pytest.approx(2 / 3)
    assert res['True Negative Rate'] == pytest.approx(2 / 3)
    assert res['Accuracy'] == pytest.approx(4 / 6)
    assert res['Positive Predictive Value'] == pytest.approx(2 / 3)


def test_anova_multiple_testing_correction_and_keys():
    res = anova_oneway_simulation(_independent_data(), np.array([3, 7]), np.array([0.0, 0.6]), np.array([40, 80]),
                                  n_repeats=30, modification_type='specified', random_state=0,
                                  multiple_testing_correction='fdr_by')
    assert np.array_equal(res['Effect Size'], [0.0, 0.6]) and np.array_equal(res['Sample Size'], [40, 80])
    adjusted = res['Adjusted']
    assert adjusted['Method'] == 'fdr_by' and np.array_equal(adjusted['Sample Size'], [40, 80])
    for metric in score_metrics:
        assert res[metric].shape == adjusted[metric].shape == (2, 2, 30)
    # the correction can only remove hits
    assert np.all(adjusted['True Positive Rate'] <= res['True Positive Rate'])
    assert np.all(adjusted['False Positive Rate'] <= res['False Positive Rate'])
    assert adjusted['True Positive Rate'][1, 1].mean() < res['True Positive Rate'][1, 1].mean()
    assert adjusted['False Positive Rate'].mean() < 0.01

    plain = anova_oneway_simulation(_independent_data(), 3, np.array([0.5]), np.array([20]), n_repeats=3,
                                    random_state=0)
    assert 'Adjusted' not in plain
    with pytest.raises(ValueError):
        anova_oneway_simulation(_independent_data(), 3, np.array([0.5]), np.array([20]),
                                multiple_testing_correction='other')


def test_anova_samples_are_not_repeated():
    data = np.arange(60, dtype=float).reshape(30, 2) + np.random.default_rng(0).normal(size=(30, 2))
    # all the rows are needed for a sample size of 15 per group
    res = anova_oneway_simulation(data, 0, np.array([0.0]), np.array([15]), n_repeats=2, random_state=0,
                                  modification_type='specified')
    assert res['Accuracy'].shape == (1, 1, 2)
    with pytest.raises(ValueError):
        anova_oneway_simulation(data, 0, np.array([0.0]), np.array([16]), n_repeats=2)


def test_power_analysis_variables_to_calculate(tutorial_data):
    data = tutorial_data[:, :12]
    arguments = dict(effect_size=np.array([0.2, 1.5]), sample_size=np.array([20, 60]), fakedata_size=600,
                     n_repeats=6, n_jobs=1, random_state=0)
    single = power_analysis(data, variables_to_calculate=np.array([2, 5, 9]), **arguments)
    assert len(single) == 3
    signature = power_analysis(data, variables_to_calculate=np.array([[2, 5, 9], [0, 1, 3]]), **arguments)
    assert len(signature) == 2
    ragged = power_analysis(data, variables_to_calculate=[np.array([2, 5]), np.array([0, 1, 3])], **arguments)
    assert len(ragged) == 2
    one = power_analysis(data, variables_to_calculate=4, **arguments)
    assert len(one) == 1
    for res in single + signature + ragged + one:
        assert res['True Positive Rate'].shape == (2, 2, 6)
        assert np.array_equal(res['Sample Size'], [20, 60])
        assert res['True Positive Rate'][1, 1].mean() > 0.9

    # data with a single variable
    assert len(power_analysis(data[:, [0]], **arguments)) == 1
    with pytest.raises(ValueError):
        power_analysis(data, model='Linear Regression', **arguments)


def test_plsda_simulation():
    pytest.importorskip('pyChemometrics')
    data = _independent_data(20)
    res = plsda_simulation(data, np.arange(5), np.array([0.0, 2.0]), np.array([15, 40]), n_repeats=6,
                           modification_type='specified', n_components=2, random_state=0)
    for metric in score_metrics:
        assert res[metric].shape == (2, 2, 6) and np.all(np.isfinite(res[metric]))
    assert np.array_equal(res['Test Set Size'], [30, 80])
    assert np.all(res['Number of Components'] == 2)
    # a large effect in 5 variables is classified almost perfectly, and no effect is classified at random
    assert res['Accuracy'][1].mean() > 0.95 and res['True Positive Rate'][1].mean() > 0.95
    assert 0.3 < res['Accuracy'][0].mean() < 0.7

    again = plsda_simulation(data, np.arange(5), np.array([0.0, 2.0]), np.array([15, 40]), n_repeats=6,
                             modification_type='specified', n_components=2, random_state=0)
    assert np.array_equal(res['Accuracy'], again['Accuracy'])
    # the data passed are never modified
    assert np.array_equal(data, _independent_data(20))


def test_plsda_simulation_options():
    pytest.importorskip('pyChemometrics')
    from pyChemometrics import ChemometricsScaler
    data = _independent_data(20)
    res = plsda_simulation(data, np.arange(5), np.array([2.0]), np.array([30]), n_repeats=3,
                           modification_type='specified', n_components=4, n_components_criteria='scree',
                           test_set_proportion=0.5, class_balance=0.4, xscaler=ChemometricsScaler(0.5),
                           random_state=0)
    assert np.array_equal(res['Test Set Size'], [30])
    assert np.all((res['Number of Components'] >= 1) & (res['Number of Components'] <= 4))
    assert res['Accuracy'].mean() > 0.9
    # more components than the training set allows
    small = plsda_simulation(data, 0, np.array([1.0]), np.array([3]), n_repeats=2, n_components=10,
                             modification_type='specified', random_state=0)
    assert np.all(small['Number of Components'] <= 5)
    with pytest.raises(ValueError):
        plsda_simulation(data, 0, np.array([1.0]), np.array([10]), n_components_criteria='other')
    with pytest.raises(ValueError):
        plsda_simulation(data, 0, np.array([1.0]), np.array([1000]), n_repeats=1)


def test_power_analysis_plsda(tutorial_data):
    pytest.importorskip('pyChemometrics')
    output = power_analysis(tutorial_data[:, :30], np.array([0.0, 1.5]), np.array([20, 40]), model='PLS-DA',
                            fakedata_size=200, n_repeats=4, n_jobs=2, random_state=0,
                            variables_to_calculate=np.array([[0, 4, 8, 12]]), n_components=2,
                            n_components_criteria='fixed')
    assert len(output) == 1
    assert output[0]['Accuracy'].shape == (2, 2, 4)
    assert output[0]['Accuracy'][1].mean() > 0.9


def test_plots(tutorial_data):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from power_analysis_simulations.plotting import plot_metric_curve, plot_metric_heatmap, plot_metric_spectrum

    data = tutorial_data[:, :8]
    output = power_analysis(data, np.array([0.2, 0.5, 0.8]), np.array([20, 50]), fakedata_size=500, n_repeats=5,
                            n_jobs=1, random_state=0, multiple_testing_correction='fdr_by')
    ax = plot_metric_heatmap(output, which_var=1, contour_level=0.5)
    assert [label.get_text() for label in ax.get_xticklabels()] == ['20', '50']
    assert ax.get_xlabel() == 'Sample Size' and ax.get_ylabel() == 'Effect Size'
    plot_metric_heatmap(output, which_var=0, plot_multiple_testing=True, interpolation='bicubic',
                        metric='False Discovery Rate')
    plot_metric_curve(output, fixed_effect_size=0.5)
    plot_metric_curve(output, fixed_sample_size=50, plot_multiple_testing=True, sd=None)
    plot_metric_spectrum(output, ref_spectrum=np.median(data, axis=0), xvar=np.arange(8), effect_size=0.5,
                         sample_size=50)
    with pytest.raises(ValueError):
        plot_metric_spectrum(output, ref_spectrum=np.median(data, axis=0), xvar=np.arange(8))
    with pytest.raises(ValueError):
        plot_metric_curve(output)

    plain = power_analysis(data, np.array([0.5]), np.array([20]), fakedata_size=500, n_repeats=3, n_jobs=1,
                           random_state=0)
    plot_metric_spectrum(plain, ref_spectrum=np.median(data, axis=0), xvar=np.arange(8))
    with pytest.raises(ValueError):
        plot_metric_heatmap(plain, plot_multiple_testing=True)
    plt.close('all')


def test_power_analysis_same_results_with_any_number_of_processes(tutorial_data):
    data = tutorial_data[:, :10]
    arguments = dict(effect_size=np.array([0.3, 0.8]), sample_size=np.array([15, 40, 60]), fakedata_size=400,
                     n_repeats=5, random_state=3, multiple_testing_correction='fdr_bh')
    # 2 signatures: with 1 process each one is a single task, and with 3 each combination is a task
    variables = [np.array([0, 3]), np.array([5])]
    one = power_analysis(data, n_jobs=1, variables_to_calculate=variables, **arguments)
    three = power_analysis(data, n_jobs=3, variables_to_calculate=variables, **arguments)
    assert len(one) == len(three) == 2
    for res_one, res_three in zip(one, three):
        for metric in score_metrics:
            assert res_one[metric].shape == (2, 3, 5)
            assert np.array_equal(res_one[metric], res_three[metric])
            assert np.array_equal(res_one['Adjusted'][metric], res_three['Adjusted'][metric])
        assert res_three['Adjusted']['Method'] == 'fdr_bh'
        assert np.array_equal(res_three['Sample Size'], [15, 40, 60])
    assert one[0]['True Positive Rate'][1, 2].mean() > 0.8


def test_worker_cells():
    data = _independent_data(10)
    arguments = dict(variables=2, effect_size=np.array([0.5, 1.0]), sample_size=np.array([20, 30]), n_repeats=4,
                     modification_type='specified', random_state=5)
    complete = anova_oneway_simulation(data, **arguments)
    part = anova_oneway_simulation(data, cells=[(1, 0)], **arguments)
    assert np.array_equal(part['Accuracy'][1, 0], complete['Accuracy'][1, 0])
    assert np.all(part['Accuracy'][0] == 0) and np.all(part['Accuracy'][1, 1] == 0)


def test_power_analysis_with_simulated_data(tutorial_data):
    from power_analysis_simulations.simulation.lognormal import simulateLogNormal
    data = tutorial_data[:, :10]
    simulated, correlation = simulateLogNormal(data, 'Estimate', 600, random_state=0, return_correlation=False)
    assert correlation is None
    arguments = dict(effect_size=np.array([1.5]), sample_size=np.array([50]), n_repeats=6, n_jobs=1, random_state=1)
    first = power_analysis(None, simulated_data=simulated, **arguments)
    again = power_analysis(None, simulated_data=simulated, **arguments)
    assert len(first) == 10
    assert all(np.array_equal(a['Accuracy'], b['Accuracy']) for a, b in zip(first, again))
    assert np.mean([res['True Positive Rate'].mean() for res in first]) > 0.9
    with pytest.raises(ValueError):
        power_analysis(None, np.array([1.0]), np.array([400]), simulated_data=simulated)


def test_power_analysis_weights_are_the_correlations(tutorial_data):
    from power_analysis_simulations.analysis import _correlation_with
    data = np.array(tutorial_data[:300, :12])
    data[:, 3] = 1.0
    with np.errstate(all='ignore'):
        full = np.nan_to_num(np.corrcoef(data, rowvar=False))
    np.fill_diagonal(full, 1)
    variables = [0, 4, np.array([1, 5, 7]), 3]
    for index, selected, weight in _correlation_with(data, variables, True, block_size=2):
        assert np.allclose(weight, full[:, selected])
    assert all(weight is None for _, _, weight in _correlation_with(data, variables, False))


@pytest.mark.parametrize('shape', [(40, 6), (8, 20)])
def test_covariance_factor_is_the_covariance_of_each_estimator(shape):
    from sklearn.covariance import OAS, LedoitWolf
    from power_analysis_simulations.simulation.copulas import covariance_factor, draw_from_factor, factor_covariance, factor_variance
    rng = np.random.default_rng(0)
    samples = rng.normal(size=shape) @ rng.normal(size=(shape[1], shape[1])) + rng.normal(size=shape[1])
    # the shrinkage estimators shrink the correlation matrix, and keep the variances of the sample covariance
    sd = samples.std(axis=0, ddof=1)
    scaled = (samples - samples.mean(axis=0)) / samples.std(axis=0)
    expected = {'Estimate': np.cov(samples, rowvar=False),
                'ShrinkageLedoitWolf': LedoitWolf().fit(scaled).covariance_ * np.outer(sd, sd),
                'ShrinkageOAS': OAS().fit(scaled).covariance_ * np.outer(sd, sd),
                'Diagonal': np.diag(np.var(samples, axis=0, ddof=1))}
    for covtype, covariance in expected.items():
        factor, noise_sd = covariance_factor(samples, covtype)
        assert np.allclose(factor_covariance(factor, noise_sd), covariance)
        assert np.allclose(factor_variance(factor, noise_sd), np.diag(covariance))
        # every estimator has the variances of the sample covariance, whatever the scale of the variables
        assert np.allclose(factor_variance(factor, noise_sd), sd ** 2)
        draws = draw_from_factor(np.random.default_rng(1), factor, noise_sd, 200000)
        assert draws.shape == (200000, shape[1])
        assert np.allclose(np.cov(draws, rowvar=False), covariance, atol=0.03 * np.abs(covariance).max())
        assert np.allclose(draws.mean(axis=0), 0, atol=0.03 * np.sqrt(np.diag(covariance).max()))
    with pytest.raises(ValueError):
        covariance_factor(samples, 'other')


@pytest.mark.parametrize('covtype', ['Estimate', 'ShrinkageLedoitWolf', 'ShrinkageOAS', 'Diagonal'])
def test_simulate_lognormal_has_the_covariance_of_the_log_data(covtype):
    from power_analysis_simulations.simulation.copulas import covariance_factor, factor_covariance
    from power_analysis_simulations.simulation.lognormal import simulateLogNormal
    rng = np.random.default_rng(0)
    data = np.exp(0.3 * rng.normal(size=(30, 5)) @ rng.normal(size=(5, 5)))
    covariance = factor_covariance(*covariance_factor(np.log(data), covtype))
    for copula in ('gaussian', 't'):
        sim, _ = simulateLogNormal(data, covtype, 200000, random_state=1, copula=copula,
                                   df=None if copula == 'gaussian' else 8)
        assert np.allclose(np.log(sim).mean(axis=0), np.log(data).mean(axis=0), atol=0.02)
        assert np.allclose(np.log(sim).var(axis=0), np.diag(covariance), rtol=0.03)
    # with the Gaussian copula, also the complete covariance
    sim, _ = simulateLogNormal(data, covtype, 200000, random_state=1)
    assert np.allclose(np.cov(np.log(sim), rowvar=False), covariance, atol=0.03 * np.abs(covariance).max())


def test_kde_copula_factor_is_its_correlation(tutorial_data):
    from scipy.stats import norm
    from power_analysis_simulations.simulation.copulas import copula_uniforms, factor_covariance
    from power_analysis_simulations.simulation.kde_copula import fitKDECopula
    data = np.array(tutorial_data[:, :15])
    data[:, 4] = 3.0
    for covtype in ('Estimate', 'ShrinkageOAS', 'ShrinkageLedoitWolf', 'Diagonal'):
        model = fitKDECopula(data, covtype)
        assert np.allclose(factor_covariance(model['factor'], model['noise_sd']), model['correlation'])
        assert np.allclose(np.diag(model['correlation']), 1)
        uniforms = copula_uniforms(None, 100000, 0, factor=model['factor'], noise_sd=model['noise_sd'])
        assert np.allclose(np.corrcoef(norm.ppf(uniforms), rowvar=False), model['correlation'], atol=0.02)
    assert np.allclose(model['correlation'], np.eye(15))


def test_simulate_lognormal_many_variables_is_fast():
    import time
    from power_analysis_simulations.simulation.lognormal import simulateLogNormal
    data = np.exp(np.random.default_rng(0).normal(size=(40, 3000)))
    start = time.time()
    for covtype in ('Estimate', 'ShrinkageLedoitWolf', 'Diagonal'):
        sim, correlation = simulateLogNormal(data, covtype, 500, random_state=0, return_correlation=False)
        assert sim.shape == (500, 3000) and correlation is None
    assert time.time() - start < 30
