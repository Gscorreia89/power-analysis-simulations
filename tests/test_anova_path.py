import os

import numpy as np
import pytest

from power_analysis_simulations.analysis import power_analysis
from power_analysis_simulations.workers import _anova_oneway_simulation
from power_analysis_simulations.scoring import score_confusionmetrics, score_metrics
from power_analysis_simulations.effects import effect_cohen_d
from power_analysis_simulations.simulation.lognormal import simulateLogNormal

DATA_FILE = os.path.join(os.path.dirname(__file__), os.pardir, 'TutorialData.csv')


@pytest.fixture(scope='module')
def tutorial_data():
    return np.genfromtxt(DATA_FILE, delimiter=',')


def test_simulate_lognormal_shapes(tutorial_data):
    sim, corr = simulateLogNormal(tutorial_data, 'ShrinkageOAS', 300, random_state=0)
    assert sim.shape == (300, tutorial_data.shape[1])
    assert corr.shape == (tutorial_data.shape[1], tutorial_data.shape[1])
    assert np.all(np.isfinite(sim)) and np.all(sim >= 0)


def test_simulate_lognormal_negative_data():
    rng = np.random.default_rng(0)
    data = rng.normal(-3, 1, size=(200, 4))
    sim, corr = simulateLogNormal(data, 'Estimate', 2000, random_state=1)
    assert np.all(np.isfinite(sim)) and np.all(np.isfinite(corr))
    assert np.allclose(sim.mean(axis=0), data.mean(axis=0), atol=0.3)


def test_effect_cohen_d_modifies_only_requested_cells():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6)) * np.arange(1, 7)
    original = x.copy()
    mask = np.array([False, False, True, False, True, False])
    effect = np.float64(2.0)

    out = effect_cohen_d(x.copy(), effect, which_vars=mask, which_samples=np.arange(10))

    changed = out != original
    assert changed[:10][:, mask].all()
    changed[:10, mask] = False
    assert not changed.any()
    assert np.allclose(out[:10, 2] - original[:10, 2], 2.0 * original[:, 2].std())
    assert effect == 2.0


def test_effect_cohen_d_proportion():
    x = np.random.default_rng(0).normal(size=(30, 20))
    out = effect_cohen_d(x.copy(), 1.0, which_vars=0.25, which_samples=np.arange(15), random_state=3)
    assert np.any(out != x, axis=0).sum() == 5


def test_score_counts():
    pvals = np.array([0.001, 0.2, 0.01, 0.9, 0.5])
    expected = np.array([1, 1, 0, 0, 0])
    res = score_confusionmetrics(pvals, expected, alpha=0.05)
    assert set(res) == set(score_metrics)
    assert res['True Positive Rate'] == pytest.approx(0.5)
    assert res['False Positive Rate'] == pytest.approx(1 / 3)
    assert res['Positive Predictive Value'] == pytest.approx(0.5)
    assert res['Accuracy'] == pytest.approx(0.6)
    assert res['F1'] == pytest.approx(0.5)


def test_score_no_hits_is_finite():
    res = score_confusionmetrics(np.array([0.5, 0.6, np.nan]), np.array([1, 0, 0]))
    assert all(np.isfinite(value) for value in res.values())
    assert res['True Positive Rate'] == 0 and res['F1'] == 0 and res['False Discovery Rate'] == 0


def test_score_weighting_schemes():
    pvals = np.array([0.001, 0.2, 0.01, 0.9])
    expected = np.array([1, 0, 0, 0])
    weights = np.array([1.0, 0.1, -0.9, 0.2])
    # variable 2 is strongly correlated, so it becomes an expected hit
    by_threshold = score_confusionmetrics(pvals, expected, weights, weighting_scheme=0.8)
    assert by_threshold['True Positive Rate'] == 1 and by_threshold['False Positive Rate'] == 0
    weighted = score_confusionmetrics(pvals, expected, weights, weighting_scheme='Weight')
    assert weighted['Positive Predictive Value'] == pytest.approx(1 / 1.9)


def _worker_data():
    rng = np.random.default_rng(0)
    return rng.normal(10, 1, size=(4000, 12))


def test_worker_targets_the_requested_variable():
    data = _worker_data()
    res = _anova_oneway_simulation(data, 7, np.array([0.0, 3.0]), np.array([30]), n_repeats=20,
                                   modification_type='specified', random_state=1)
    for metric in score_metrics:
        assert res[metric].shape == (2, 1, 20)
        assert np.all(np.isfinite(res[metric]))
    # A huge effect is always found, and the false positive rate stays close to alpha
    assert res['True Positive Rate'][1].mean() == 1
    assert res['False Positive Rate'][1].mean() < 0.15
    # Without an effect, the "power" is the type I error rate
    assert res['True Positive Rate'][0].mean() < 0.3


def test_worker_power_matches_theory():
    # Two-sample t-test with d=0.5 and 64 per group has 80% power
    res = _anova_oneway_simulation(_worker_data(), np.arange(12), np.array([0.5]), np.array([64]),
                                   n_repeats=200, modification_type='specified', random_state=2)
    assert res['True Positive Rate'].mean() == pytest.approx(0.8, abs=0.05)


def test_worker_correlation_modes_and_scoring():
    data = _worker_data()
    data[:, 1] = data[:, 0] + np.random.default_rng(5).normal(0, 0.1, size=data.shape[0])
    weight = np.corrcoef(data, rowvar=False)[:, 0]
    for modification_type in ('correlation', 'correlation_weighted'):
        res = _anova_oneway_simulation(data, 0, np.array([3.0]), np.array([30]), n_repeats=10, weight=weight,
                                       modification_type=modification_type, weighting_scheme=0.8,
                                       random_state=3)
        assert res['True Positive Rate'].mean() == 1
        assert res['False Positive Rate'].mean() < 0.2


def test_worker_proportion_and_class_balance():
    res = _anova_oneway_simulation(_worker_data(), 0.5, np.array([3.0]), np.array([40]), n_repeats=10,
                                   modification_type='proportion', class_balance=0.25, random_state=4)
    assert res['True Positive Rate'].mean() == 1
    with pytest.raises(TypeError):
        _anova_oneway_simulation(_worker_data(), 3, np.array([1.0]), np.array([10]),
                                 modification_type='proportion')


def test_worker_is_reproducible():
    args = (_worker_data(), 2, np.array([0.5]), np.array([20]))
    first = _anova_oneway_simulation(*args, n_repeats=5, random_state=11)
    second = _anova_oneway_simulation(*args, n_repeats=5, random_state=11)
    for metric in score_metrics:
        assert np.array_equal(first[metric], second[metric])


def test_power_analysis_end_to_end(tutorial_data):
    effect_size = np.array([0.2, 1.5])
    sample_size = np.array([10, 60])
    output = power_analysis(tutorial_data[:, :6], effect_size, sample_size, fakedata_size=1000, n_repeats=8,
                            n_jobs=2, random_state=0)
    assert len(output) == 6
    for res in output:
        for metric in score_metrics:
            assert res[metric].shape == (2, 2, 8)
            assert np.all(np.isfinite(res[metric]))
    tpr = np.mean([res['True Positive Rate'].mean(axis=2) for res in output], axis=0)
    assert tpr[1, 1] > 0.95 and tpr[1, 1] > tpr[0, 0]

    with pytest.raises(ValueError):
        power_analysis(tutorial_data[:, :6], effect_size, sample_size, model='Linear Regression')


def test_simulate_lognormal_positive_data_keeps_its_shape():
    from scipy.stats import skew
    rng = np.random.default_rng(0)
    data = np.exp(rng.normal(np.log(1e-3), 0.5, size=(400, 3)))
    sim, _ = simulateLogNormal(data, 'Estimate', 20000, random_state=1)
    assert np.all(sim > 0)
    assert np.allclose(sim.mean(axis=0), data.mean(axis=0), rtol=0.1)
    assert np.all(skew(sim) > 1)


def test_simulate_lognormal_offset_argument(tutorial_data):
    with pytest.raises(ValueError):
        simulateLogNormal(tutorial_data, 'Estimate', 10, offset=0)
    sim, _ = simulateLogNormal(tutorial_data, 'Diagonal', 500, random_state=0, offset=1e-4)
    assert sim.shape == (500, tutorial_data.shape[1]) and np.all(sim >= 0)


def test_zero_inflated_bivariate_cdf():
    from scipy.stats import multivariate_normal
    from power_analysis_simulations.simulation.zero_inflated import _bivariate_normal_cdf
    for h, k, rho in [(-1, -0.5, 0.9), (0.3, -1, -0.6), (1, 1, 0.5), (-0.2, 0.4, 0.0)]:
        expected = multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([h, k])
        assert _bivariate_normal_cdf(h, k, np.array([rho]))[0] == pytest.approx(expected, abs=1e-6)


def test_zero_inflated_recovers_known_model():
    from power_analysis_simulations.simulation.zero_inflated import fitZeroInflated, sampleZeroInflated
    truth = {'zero_probability': np.array([0.0, 0.3, 0.6]), 'lam': np.array([0.0, 0.0, 0.5]),
             'mu': np.array([0.0, 1.0, 1.5]), 'sigma': np.array([0.5, 0.4, 0.3]),
             'correlation': np.array([[1, 0.6, -0.2], [0.6, 1, 0.5], [-0.2, 0.5, 1.0]])}
    data = sampleZeroInflated(truth, 3000, random_state=0)
    fitted = fitZeroInflated(data)
    assert np.allclose(fitted['zero_probability'], truth['zero_probability'], atol=0.03)
    assert np.allclose(fitted['correlation'], truth['correlation'], atol=0.06)

    sim = sampleZeroInflated(fitted, 20000, random_state=1)
    assert np.allclose(sim.mean(axis=0), data.mean(axis=0), rtol=0.05)
    assert np.allclose(sim.std(axis=0), data.std(axis=0), rtol=0.1)


def test_zero_inflated_tutorial_data(tutorial_data):
    from power_analysis_simulations.simulation.zero_inflated import simulateZeroInflated
    sim, corr = simulateZeroInflated(tutorial_data, 'Estimate', 20000, random_state=0)
    assert sim.shape == (20000, tutorial_data.shape[1])
    assert np.all(np.isfinite(sim)) and np.all(sim >= 0) and np.all(np.isfinite(corr))
    # zeros only where the data has zeros, and in the same proportion
    assert np.allclose((sim == 0).mean(axis=0), (tutorial_data == 0).mean(axis=0), atol=0.02)
    assert np.allclose(sim.mean(axis=0), tutorial_data.mean(axis=0), rtol=0.1)
    # the standard deviation of a sample of the most heavy tailed variables is itself very variable
    sd_ratio = sim.std(axis=0) / tutorial_data.std(axis=0)
    assert np.all(np.abs(np.quantile(sd_ratio, [0.02, 0.5, 0.98]) - 1) < 0.1)
    real_corr = np.corrcoef(tutorial_data, rowvar=False)
    assert np.abs(corr - real_corr).mean() < 0.08


def test_zero_inflated_degenerate_variables():
    from power_analysis_simulations.simulation.zero_inflated import simulateZeroInflated
    rng = np.random.default_rng(0)
    data = np.exp(rng.normal(size=(60, 4)))
    data[:, 1] = 0            # always 0
    data[1:, 2] = 0           # a single value which is not 0
    data[:, 3] = 2.5          # constant
    for covtype in ('Estimate', 'ShrinkageOAS', 'ShrinkageLedoitWolf', 'Diagonal'):
        sim, corr = simulateZeroInflated(data, covtype, 500, random_state=0)
        assert np.all(np.isfinite(sim)) and np.all(np.isfinite(corr))
        assert np.all(sim[:, 1] == 0) and np.allclose(sim[:, 3], 2.5)
    with pytest.raises(ValueError):
        simulateZeroInflated(-data, 'Estimate', 10)


def test_power_analysis_zero_inflated(tutorial_data):
    # the last variable used here has 9% of zeros
    columns = np.flatnonzero((tutorial_data == 0).mean(axis=0) > 0.05)[:3]
    output = power_analysis(tutorial_data[:, columns], np.array([1.5]), np.array([60]), simmodel='zeroinflated',
                            fakedata_size=1000, n_repeats=8, n_jobs=1, random_state=0)
    assert len(output) == 3
    assert np.mean([res['True Positive Rate'].mean() for res in output]) > 0.9


def test_kde_copula_distribution_function():
    from scipy.stats import gaussian_kde
    from power_analysis_simulations.simulation.kde_copula import _bandwidth, _kde_distribution
    x = np.random.default_rng(0).normal(5, 2, 100)
    bandwidth = _bandwidth(x, 0.3)
    grid, cdf = _kde_distribution(x, bandwidth, False)
    kde = gaussian_kde(x, 0.3)
    for i in range(0, grid.size, 100):
        assert cdf[i] == pytest.approx(kde.integrate_box_1d(-np.inf, grid[i]), abs=1e-9)
    # with the reflection at 0, all the distribution is above 0
    grid, cdf = _kde_distribution(np.abs(x - 5), bandwidth, True)
    assert grid[0] == 0 and cdf[0] == 0 and cdf[-1] == pytest.approx(1, abs=1e-4)


def test_kde_copula_reproduces_margins_and_correlation():
    from scipy.stats import ks_2samp, spearmanr
    from power_analysis_simulations.simulation.kde_copula import simulateKDECopula
    rng = np.random.default_rng(0)
    latent = rng.multivariate_normal([0, 0, 0], [[1, 0.7, -0.3], [0.7, 1, 0], [-0.3, 0, 1]], 1500)
    # a bimodal, a skewed and a normal variable with negative values
    data = np.column_stack([latent[:, 0] + 3 * np.tanh(2 * latent[:, 0]),
                            np.exp(latent[:, 1]), latent[:, 2]])
    # a small bandwidth, because the rules of thumb smooth too much a bimodal variable
    sim, corr = simulateKDECopula(data, 'Estimate', 20000, random_state=1, bw_method=0.1)
    for j in range(3):
        assert ks_2samp(data[:, j], sim[:, j]).statistic < 0.05
    assert np.allclose(spearmanr(sim).statistic, spearmanr(data).statistic, atol=0.05)
    assert sim[:, 2].min() < 0
    # the bimodal variable is still bimodal
    assert np.mean(np.abs(sim[:, 0]) < 0.5) < 0.5 * np.mean((np.abs(sim[:, 0]) > 3) & (np.abs(sim[:, 0]) < 4))


def test_kde_copula_tutorial_data(tutorial_data):
    from power_analysis_simulations.simulation.kde_copula import simulateKDECopula
    sim, corr = simulateKDECopula(tutorial_data, 'Estimate', 20000, random_state=0)
    assert np.all(np.isfinite(sim)) and np.all(sim >= 0) and np.all(np.isfinite(corr))
    assert np.allclose((sim == 0).mean(axis=0), (tutorial_data == 0).mean(axis=0), atol=0.02)
    assert np.allclose(sim.mean(axis=0), tutorial_data.mean(axis=0), rtol=0.1)
    assert np.allclose(sim.std(axis=0), tutorial_data.std(axis=0), rtol=0.15)

    # without the zero inflation there are no exact zeros
    sim, _ = simulateKDECopula(tutorial_data[:, :20], 'Diagonal', 2000, random_state=0, zero_inflated=False)
    assert np.all(sim > 0)


def test_kde_copula_degenerate_variables_and_arguments():
    from power_analysis_simulations.simulation.kde_copula import simulateKDECopula
    rng = np.random.default_rng(0)
    data = np.exp(rng.normal(size=(60, 4)))
    data[:, 1] = 0            # always 0
    data[1:, 2] = 0           # a single value which is not 0
    data[:, 3] = 2.5          # constant
    for covtype in ('Estimate', 'ShrinkageOAS', 'ShrinkageLedoitWolf', 'Diagonal'):
        sim, corr = simulateKDECopula(data, covtype, 500, random_state=0)
        assert np.all(np.isfinite(sim)) and np.all(np.isfinite(corr))
        assert np.all(sim[:, 1] == 0) and np.allclose(sim[:, 3], 2.5)
        assert set(np.unique(sim[:, 2])) <= {0.0, data[0, 2]}
    with pytest.raises(ValueError):
        simulateKDECopula(data, 'Estimate', 10, bw_method='other')
    with pytest.raises(ValueError):
        simulateKDECopula(-data, 'Estimate', 10, zero_inflated=True)


def test_power_analysis_kde_copula(tutorial_data):
    output = power_analysis(tutorial_data[:, :4], np.array([1.5]), np.array([60]), simmodel='kdecopula',
                            fakedata_size=1000, n_repeats=8, n_jobs=1, random_state=0)
    assert len(output) == 4
    assert np.mean([res['True Positive Rate'].mean() for res in output]) > 0.9


def _joint_tail_fraction(x, q=0.02):
    """Proportion of samples where the first 2 variables are both below their q quantile."""
    low = x[:, :2] <= np.quantile(x[:, :2], q, axis=0)
    return np.mean(low[:, 0] & low[:, 1])


def test_t_copula_uniforms_and_df_estimation():
    from scipy.stats import norm
    from power_analysis_simulations.simulation.copulas import copula_uniforms, estimate_t_copula_df, rank_uniforms
    correlation = np.array([[1, 0.6, 0.2, 0], [0.6, 1, 0.3, 0], [0.2, 0.3, 1, -0.5], [0, 0, -0.5, 1.0]])
    gaussian = copula_uniforms(correlation, 40000, 0)
    t_copula = copula_uniforms(correlation, 40000, 0, copula='t', df=4)
    for uniforms in (gaussian, t_copula):
        # uniform margins and the correlation requested
        assert np.allclose(np.quantile(uniforms, [0.1, 0.5, 0.9], axis=0), [[0.1], [0.5], [0.9]], atol=0.01)
        assert np.allclose(np.corrcoef(norm.ppf(uniforms), rowvar=False), correlation, atol=0.04)
    # more joint extreme values with the t copula
    assert _joint_tail_fraction(t_copula) > 1.3 * _joint_tail_fraction(gaussian)

    sample = rank_uniforms(t_copula[:1500])
    assert estimate_t_copula_df(sample, correlation) == pytest.approx(4, abs=1)
    assert estimate_t_copula_df(rank_uniforms(gaussian[:1500]), correlation) > 30

    with pytest.raises(ValueError):
        copula_uniforms(correlation, 10, 0, copula='clayton')
    with pytest.raises(ValueError):
        copula_uniforms(correlation, 10, 0, copula='gaussian', df=4)


@pytest.mark.parametrize('simulator_name', ['simulateLogNormal', 'simulateZeroInflated', 'simulateKDECopula'])
def test_t_copula_in_every_simulation_model(simulator_name):
    import importlib
    from scipy.stats import norm
    from power_analysis_simulations.simulation.copulas import copula_uniforms
    simulator = getattr(importlib.import_module("power_analysis_simulations.simulation"), simulator_name)
    # data with a t copula (df=3) and log-normal variables
    correlation = 0.6 * np.eye(4) + 0.4
    data = np.exp(0.5 * norm.ppf(copula_uniforms(correlation, 800, 0, 't', 3)))

    gaussian, _ = simulator(data, 'Estimate', 40000, random_state=1)
    estimated, corr = simulator(data, 'Estimate', 40000, random_state=1, copula='t')
    fixed, _ = simulator(data, 'Estimate', 40000, random_state=1, copula='t', df=3)
    assert np.all(np.isfinite(estimated)) and np.all(np.isfinite(corr))
    # the same distribution for each variable, but more joint extreme values, as in the data
    assert np.allclose(np.median(estimated, axis=0), np.median(gaussian, axis=0), rtol=0.05)
    assert np.allclose(np.log(estimated).std(axis=0), np.log(gaussian).std(axis=0), rtol=0.05)
    assert _joint_tail_fraction(estimated) > 1.3 * _joint_tail_fraction(gaussian)
    assert _joint_tail_fraction(fixed) > 1.3 * _joint_tail_fraction(gaussian)


def test_t_copula_df_needs_continuous_variables():
    from power_analysis_simulations.simulation.zero_inflated import simulateZeroInflated
    data = np.exp(np.random.default_rng(0).normal(size=(50, 3)))
    data[:10, :2] = 0
    with pytest.raises(ValueError):
        simulateZeroInflated(data, 'Estimate', 10, copula='t')
    sim, _ = simulateZeroInflated(data, 'Estimate', 200, random_state=0, copula='t', df=5)
    assert sim.shape == (200, 3)


def test_power_analysis_t_copula(tutorial_data):
    output = power_analysis(tutorial_data[:, :4], np.array([1.5]), np.array([60]), simmodel='kdecopula',
                            copula='t', fakedata_size=1000, n_repeats=8, n_jobs=1, random_state=0)
    assert np.mean([res['True Positive Rate'].mean() for res in output]) > 0.9
