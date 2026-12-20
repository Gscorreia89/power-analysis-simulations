import numpy as np
import pytest
import scipy.stats as scistats
from scipy.optimize import minimize

from power_analysis_simulations.analysis import power_analysis
from power_analysis_simulations.workers import (anova_oneway_simulation, linear_regression_simulation,
                                    logistic_regression_simulation, linear_regression_multivariate_simulation,
                                    power_analysis_types)
from power_analysis_simulations.effects import effect_correlation, outcome_multiple_regression
from power_analysis_simulations.regression import univariate_linear_pvalues, univariate_logistic_pvalues, multiple_linear_regression


@pytest.fixture(scope='module')
def mixed_data():
    """Variables on very different scales, some associated with a binary outcome, and a constant one."""
    rng = np.random.default_rng(0)
    n_samples, n_vars = 80, 12
    x = rng.lognormal(size=(n_samples, n_vars)) * rng.uniform(1e-4, 1e4, size=n_vars)
    outcome = (rng.random(n_samples) < 0.4).astype(float)
    x[:, :4] += np.outer(outcome, x[:, :4].std(axis=0) * [0.3, 0.6, 1, 2])
    x[:, 7] = 3.0
    return x, outcome


def test_linear_pvalues_match_scipy(mixed_data):
    x, _ = mixed_data
    outcome = np.random.default_rng(1).normal(size=x.shape[0])
    pvalues = univariate_linear_pvalues(x, outcome)
    for var in range(x.shape[1]):
        expected = 1.0 if var == 7 else scistats.linregress(x[:, var], outcome).pvalue
        assert pvalues[var] == pytest.approx(expected, rel=1e-9)
    # a single variable can be a vector
    assert univariate_linear_pvalues(x[:, 0], outcome)[0] == pytest.approx(pvalues[0])
    with pytest.raises(ValueError):
        univariate_linear_pvalues(x, np.ones(x.shape[0]))
    with pytest.raises(ValueError):
        univariate_linear_pvalues(x, outcome[:-1])


def test_logistic_lrt_matches_direct_maximization(mixed_data):
    x, outcome = mixed_data
    pvalues = univariate_logistic_pvalues(x, outcome)
    proportion = outcome.mean()
    null_loglik = outcome.size * (proportion * np.log(proportion) + (1 - proportion) * np.log(1 - proportion))

    for var in range(x.shape[1]):
        if var == 7:
            assert pvalues[var] == 1.0
            continue
        z = (x[:, var] - x[:, var].mean()) / x[:, var].std()

        def negative_loglik(beta):
            eta = beta[0] + beta[1] * z
            return -np.sum(outcome * eta - np.logaddexp(0, eta))

        fit = minimize(negative_loglik, np.zeros(2), method='BFGS', options={'gtol': 1e-10})
        expected = scistats.chi2.sf(2 * (-fit.fun - null_loglik), 1)
        assert pvalues[var] == pytest.approx(expected, rel=1e-5)

    # the first variables are associated with the outcome, with increasing strength
    assert pvalues[3] < pvalues[2] < 0.01


def test_logistic_wald_matches_statsmodels(mixed_data):
    sm = pytest.importorskip('statsmodels.api')
    x, outcome = mixed_data
    pvalues = univariate_logistic_pvalues(x, outcome, test='wald')
    for var in range(x.shape[1]):
        if var == 7:
            assert pvalues[var] == 1.0
            continue
        model = sm.Logit(outcome, sm.add_constant(x[:, var] / x[:, var].std())).fit(disp=0)
        assert pvalues[var] == pytest.approx(model.pvalues[1], rel=1e-4)


def test_logistic_perfect_separation_and_arguments():
    rng = np.random.default_rng(2)
    outcome = np.r_[np.zeros(10), np.ones(10)]
    x = np.c_[outcome + 0.01 * rng.normal(size=20), rng.normal(size=20)]
    # the likelihood ratio test finds a variable which separates the groups, the Wald test does not
    lrt = univariate_logistic_pvalues(x, outcome)
    wald = univariate_logistic_pvalues(x, outcome, test='wald')
    assert lrt[0] < 1e-5 and np.all(np.isfinite(lrt))
    assert wald[0] > 0.5 and np.all(np.isfinite(wald))

    with pytest.raises(ValueError):
        univariate_logistic_pvalues(x, outcome, test='score')
    with pytest.raises(ValueError):
        univariate_logistic_pvalues(x, np.zeros(20))
    with pytest.raises(ValueError):
        univariate_logistic_pvalues(x, outcome * 2)


def test_effect_correlation():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 2, size=(20000, 4))
    original = x.copy()
    outcome = rng.normal(size=20000)
    effect_correlation(x, outcome, 0.4, which_vars=[1, 3])
    # only the requested variables are modified, and they have the requested correlation with the outcome
    assert np.array_equal(x[:, [0, 2]], original[:, [0, 2]])
    correlation = [np.corrcoef(x[:, var], outcome)[0, 1] for var in range(4)]
    assert correlation[1] == pytest.approx(0.4, abs=0.02)
    assert correlation[3] == pytest.approx(0.4, abs=0.02)
    assert abs(correlation[0]) < 0.03

    # negative correlation, Boolean mask and weights
    x = original.copy()
    effect_correlation(x, outcome, -0.4, which_vars=np.array([True, False, False, False]),
                       weight=np.array([0.5, 1, 1, 1]))
    slope = np.polyfit((outcome - outcome.mean()) / outcome.std(), x[:, 0], 1)[0]
    assert slope == pytest.approx(-0.5 * 0.4 / np.sqrt(1 - 0.4 ** 2) * original[:, 0].std(), rel=0.05)
    with pytest.raises(ValueError):
        effect_correlation(x, outcome, 1.0)


@pytest.fixture(scope='module')
def normal_pool():
    return np.random.default_rng(4).normal(10, 2, size=(4000, 20))


def test_linear_regression_worker_matches_theory(normal_pool):
    results = linear_regression_simulation(normal_pool, 0, [0, 0.3], [50, 100], n_repeats=400,
                                           modification_type='specified', random_state=1)
    power = results['True Positive Rate'].mean(axis=2)
    # no effect: the significance threshold
    assert power[0].mean() == pytest.approx(0.05, abs=0.03)
    assert results['False Positive Rate'].mean() == pytest.approx(0.05, abs=0.01)
    # test of a correlation of 0.3 with 50 and with 100 samples (in total)
    for column, n_samples in enumerate((50, 100)):
        dof = n_samples - 2
        noncentrality = 0.3 / np.sqrt(1 - 0.3 ** 2) * np.sqrt(n_samples)
        critical = scistats.t.ppf(0.975, dof)
        theory = scistats.nct.sf(critical, dof, noncentrality) + scistats.nct.cdf(-critical, dof, noncentrality)
        assert power[1, column] == pytest.approx(theory, abs=0.07)


def test_linear_regression_worker_uses_the_total_sample_size(normal_pool):
    # a sample size of 60 needs 60 samples, and not 120
    results = linear_regression_simulation(normal_pool[:60], 0, [0.5], [60], n_repeats=5, random_state=0,
                                           multiple_testing_correction='fdr_bh')
    assert results['True Positive Rate'].shape == (1, 1, 5)
    assert results['Adjusted']['Method'] == 'fdr_bh'
    with pytest.raises(ValueError):
        linear_regression_simulation(normal_pool, 0, [1.0], [60])
    with pytest.raises(ValueError):
        linear_regression_simulation(normal_pool, 0, [0.5], [2])


def test_logistic_regression_worker(normal_pool):
    arguments = dict(n_repeats=300, modification_type='specified', random_state=1)
    logistic = logistic_regression_simulation(normal_pool, 0, [0, 0.5, 0.8], [50], **arguments)
    anova = anova_oneway_simulation(normal_pool, 0, [0, 0.5, 0.8], [50], **arguments)
    power = logistic['True Positive Rate'].mean(axis=2)[:, 0]
    assert power[0] < 0.12 and power[0] < power[1] < power[2]
    assert logistic['False Positive Rate'].mean() == pytest.approx(0.05, abs=0.015)
    # with one normal variable and 2 groups, the power is close to the power of the ANOVA
    assert power == pytest.approx(anova['True Positive Rate'].mean(axis=2)[:, 0], abs=0.06)

    # an odds ratio per standard deviation of exp(d) is the same as Cohen's d
    as_d = logistic_regression_simulation(normal_pool, 0, [0.5], [40], n_repeats=10, random_state=2)
    as_or = logistic_regression_simulation(normal_pool, 0, [np.exp(0.5)], [40], n_repeats=10, random_state=2,
                                           effect_size_type='odds_ratio')
    assert np.array_equal(as_d['True Positive Rate'], as_or['True Positive Rate'])
    assert as_or['Effect Size'][0] == pytest.approx(np.exp(0.5))

    wald = logistic_regression_simulation(normal_pool, 0, [0.8], [50], n_repeats=50, random_state=2, test='wald',
                                          class_balance=0.3, multiple_testing_correction='bonferroni')
    assert wald['True Positive Rate'].mean() > 0.5
    assert 'Adjusted' in wald

    with pytest.raises(ValueError):
        logistic_regression_simulation(normal_pool, 0, [0], [40], effect_size_type='odds_ratio')
    with pytest.raises(ValueError):
        logistic_regression_simulation(normal_pool, 0, [0.5], [40], test='score')


@pytest.mark.parametrize('model', ['Linear Regression', 'Logistic Regression'])
def test_power_analysis_regression_models(model, normal_pool):
    assert model in power_analysis_types
    data = normal_pool[:150, :6]
    arguments = dict(model=model, n_repeats=8, random_state=3, fakedata_size=600)
    results = power_analysis(data, [0.1, 0.6], [30, 60], n_jobs=1, **arguments)
    assert len(results) == 6
    power = np.mean([res['True Positive Rate'].mean(axis=2) for res in results], axis=0)
    assert power[1, 1] > power[0, 0]
    # same results in parallel
    parallel = power_analysis(data, [0.1, 0.6], [30, 60], n_jobs=2, **arguments)
    for one, other in zip(results, parallel):
        assert np.array_equal(one['True Positive Rate'], other['True Positive Rate'])


def test_power_analysis_linear_regression_simulated_data(normal_pool):
    # the linear regression needs as many simulated samples as the largest sample size, the others twice that
    simulated = normal_pool[:100, :5]
    results = power_analysis(None, [0.5], [100], model='Linear Regression', simulated_data=simulated,
                             variables_to_calculate=[0], n_repeats=4, n_jobs=1, random_state=0)
    assert results[0]['True Positive Rate'].shape == (1, 1, 4)
    with pytest.raises(ValueError):
        power_analysis(None, [0.5], [100], model='Logistic Regression', simulated_data=simulated,
                       variables_to_calculate=[0], n_repeats=4, n_jobs=1, random_state=0)


def test_multiple_linear_regression_fit():
    rng = np.random.default_rng(5)
    n_samples = 60
    x = rng.lognormal(size=(n_samples, 5)) * rng.uniform(1e-3, 1e3, size=5)
    outcome = x[:, 0] / x[:, 0].std() + 0.5 * x[:, 3] / x[:, 3].std() + rng.normal(size=n_samples)
    fit = multiple_linear_regression(x, outcome)

    # reference: least squares with an intercept, and the usual formulas
    design = np.c_[np.ones(n_samples), x / x.std(axis=0)]
    beta, residual_ss = np.linalg.lstsq(design, outcome, rcond=None)[:2]
    dof = n_samples - 6
    standard_error = np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * residual_ss[0] / dof)
    expected = 2 * scistats.t.sf(np.abs(beta / standard_error), dof)[1:]
    assert fit['pvalues'] == pytest.approx(expected, rel=1e-8)
    assert fit['coefficients'] == pytest.approx(beta[1:], rel=1e-8)
    total_ss = np.sum((outcome - outcome.mean()) ** 2)
    assert fit['r2'] == pytest.approx(1 - residual_ss[0] / total_ss)
    f_statistic = ((total_ss - residual_ss[0]) / 5) / (residual_ss[0] / dof)
    assert fit['model_pvalue'] == pytest.approx(scistats.f.sf(f_statistic, 5, dof), rel=1e-8)
    assert fit['dof'] == dof

    # with a single variable it is the simple linear regression
    assert multiple_linear_regression(x[:, 0], outcome)['pvalues'][0] == pytest.approx(
        univariate_linear_pvalues(x[:, 0], outcome)[0])

    # a constant variable and a repeated one do not break the model
    aliased = multiple_linear_regression(np.c_[x, np.ones(n_samples), x[:, 2]], outcome)
    assert np.all(np.isfinite(aliased['pvalues'])) and aliased['pvalues'][5] == 1.0
    assert aliased['dof'] == dof
    with pytest.raises(ValueError):
        multiple_linear_regression(x[:6], outcome[:6])


def test_outcome_multiple_regression():
    rng = np.random.default_rng(6)
    x = rng.normal(3, [1, 10, 100, 1000], size=(40000, 4))
    original = x.copy()
    outcome = outcome_multiple_regression(x, 0.36, which_vars=[0, 2], random_state=1)
    assert np.array_equal(x, original)
    fit = multiple_linear_regression(x, outcome)
    assert fit['r2'] == pytest.approx(0.36, abs=0.01)
    # the same standardized coefficient for the 2 variables, whatever their scale, and none for the others
    assert fit['coefficients'][0] == pytest.approx(fit['coefficients'][2], rel=0.05)
    assert np.all(np.abs(fit['coefficients'][[1, 3]]) < 0.02)

    weighted = outcome_multiple_regression(x, 0.36, which_vars=[0, 2], weight=np.array([1, 0, 0.5, 0]),
                                           random_state=1)
    coefficients = multiple_linear_regression(x, weighted)['coefficients']
    assert coefficients[2] == pytest.approx(0.5 * coefficients[0], rel=0.05)

    # without effect the outcome is noise, and the same seed gives the same outcome
    assert abs(np.corrcoef(outcome_multiple_regression(x, 0, which_vars=0, random_state=2), x[:, 0])[0, 1]) < 0.02
    assert np.array_equal(outcome, outcome_multiple_regression(x, 0.36, which_vars=[0, 2], random_state=1))
    with pytest.raises(ValueError):
        outcome_multiple_regression(x, 1.0, which_vars=0)


def test_multivariate_regression_worker_matches_theory():
    pool = np.random.default_rng(7).normal(size=(5000, 6))
    results = linear_regression_multivariate_simulation(pool, 0, [0, 0.15], [80], n_repeats=500, random_state=1)
    model_power = results['Model Significant'].mean(axis=2)[:, 0]
    assert model_power[0] == pytest.approx(0.05, abs=0.03)
    assert results['False Positive Rate'].mean() == pytest.approx(0.05, abs=0.01)
    # F test of the model: 6 predictors, 80 samples, noncentrality f2 * n
    dof = 80 - 7
    noncentrality = 0.15 / (1 - 0.15) * 80
    theory = scistats.ncf.sf(scistats.f.ppf(0.95, 6, dof), 6, dof, noncentrality)
    assert model_power[1] == pytest.approx(theory, abs=0.06)
    # the test of the single coefficient with an effect has more power than the test of the model
    assert results['True Positive Rate'].mean(axis=2)[1, 0] > model_power[1]
    assert results['R2'].mean(axis=2)[1, 0] > results['R2'].mean(axis=2)[0, 0]

    # a predictor correlated with the one with the effect is not a hit, and it lowers the power
    correlated = pool.copy()
    correlated[:, 1] = 0.9 * correlated[:, 0] + np.sqrt(1 - 0.81) * correlated[:, 1]
    independent_power = results['True Positive Rate'].mean(axis=2)[1, 0]
    with_neighbour = linear_regression_multivariate_simulation(correlated, 0, [0.15], [80], n_repeats=300,
                                                               random_state=1)
    assert with_neighbour['True Positive Rate'].mean() < independent_power - 0.2
    assert with_neighbour['False Positive Rate'].mean() == pytest.approx(0.05, abs=0.02)


def test_multivariate_regression_worker_arguments():
    rng = np.random.default_rng(8)
    pool = rng.normal(size=(600, 30))
    pool[:, 1] = pool[:, 0] + 0.2 * rng.normal(size=600)
    weight = np.corrcoef(pool, rowvar=False)[:, 0]

    # only the predictors are in the model: 30 variables would need 32 samples
    with pytest.raises(ValueError):
        linear_regression_multivariate_simulation(pool, 0, [0.3], [20], n_repeats=3)
    results = linear_regression_multivariate_simulation(pool, np.array([0, 4]), [0.5], [20], n_repeats=30,
                                                        predictors=[0, 1, 4, 7], random_state=0,
                                                        multiple_testing_correction='fdr_bh')
    assert results['True Positive Rate'].shape == (1, 1, 30)
    assert results['Adjusted']['Method'] == 'fdr_bh'
    assert set(np.unique(results['Model Significant'])) <= {0.0, 1.0}
    # the rates are over the 4 predictors: 2 with an effect and 2 without
    assert set(np.unique(results['True Positive Rate'])) <= {0.0, 0.5, 1.0}

    # the variables with an effect must be in the model
    with pytest.raises(ValueError):
        linear_regression_multivariate_simulation(pool, 5, [0.3], [20], predictors=[0, 1, 4, 7])
    with pytest.raises(ValueError):
        linear_regression_multivariate_simulation(pool, 0, [1.0], [50], predictors=[0, 1])

    for modification_type, variables in (('correlation', 0), ('correlation_weighted', 0), ('proportion', 0.5)):
        results = linear_regression_multivariate_simulation(pool, variables, [0.6], [60], n_repeats=20,
                                                            predictors=np.arange(6), weight=weight,
                                                            modification_type=modification_type, random_state=0)
        assert results['Model Significant'].mean() > 0.9

    one = linear_regression_multivariate_simulation(pool, 0, [0.2, 0.4], [40, 60], n_repeats=5,
                                                    predictors=np.arange(6), random_state=3)
    part = linear_regression_multivariate_simulation(pool, 0, [0.2, 0.4], [40, 60], n_repeats=5,
                                                     predictors=np.arange(6), random_state=3, cells=[(1, 0)])
    assert np.array_equal(one['R2'][1, 0], part['R2'][1, 0]) and np.all(part['R2'][0, 0] == 0)


def test_power_analysis_multivariate_regression(normal_pool):
    assert 'Multivariate Linear Regression' in power_analysis_types
    arguments = dict(model='Multivariate Linear Regression', simulated_data=normal_pool[:80, :6],
                     variables_to_calculate=[[0, 1], [2]], n_repeats=10, random_state=0)
    # 80 simulated samples are enough for a sample size of 80, as there are no groups
    results = power_analysis(None, [0.05, 0.5], [40, 80], n_jobs=1, **arguments)
    assert len(results) == 2
    for res in results:
        assert res['Model Significant'].shape == (2, 2, 10)
        assert res['Model Significant'].mean(axis=2)[1, 1] >= res['Model Significant'].mean(axis=2)[0, 0]
    parallel = power_analysis(None, [0.05, 0.5], [40, 80], n_jobs=2, **arguments)
    for one, other in zip(results, parallel):
        for key in ('True Positive Rate', 'Model Significant', 'R2'):
            assert np.array_equal(one[key], other[key])


@pytest.fixture(scope='module')
def factor_pool():
    """Two groups of 10 variables, each following a common factor, and 40 independent variables."""
    rng = np.random.default_rng(9)
    n_samples = 5000
    factors = rng.normal(size=(n_samples, 2))
    data = rng.normal(size=(n_samples, 60))
    data[:, :10] += 2 * factors[:, [0]]
    data[:, 10:20] += 2 * factors[:, [1]]
    return data * rng.uniform(0.01, 100, size=60)


def test_pls_regression_worker(factor_pool):
    pytest.importorskip('pyChemometrics')
    from power_analysis_simulations.workers import pls_regression_simulation, pls_regression_metrics
    signature = np.arange(5)
    results = pls_regression_simulation(factor_pool, signature, [0, 0.3, 0.6], [30, 100], n_repeats=200,
                                        n_components=2, random_state=1)
    for key in pls_regression_metrics + ['Number of Components']:
        assert results[key].shape == (3, 2, 200)
    assert np.array_equal(results['Test Set Size'], [30, 100])
    power = results['Model Significant'].mean(axis=2)
    # without an effect, the model is significant in a proportion alpha of the repeats
    assert power[0].mean() == pytest.approx(0.05, abs=0.03)
    assert results['Correlation'].mean(axis=2)[0] == pytest.approx(0, abs=0.04)
    assert np.all(results['Q2'].mean(axis=2)[0] < 0)
    # the power and the Q2 increase with the effect and with the sample size
    assert power[0, 0] < power[1, 0] < power[2, 0] and power[1, 0] < power[1, 1]
    q2 = results['Q2'].mean(axis=2)
    assert q2[1, 1] > q2[1, 0] and q2[2, 1] > q2[1, 1]
    # the Q2 cannot exceed the R2 of the outcome, and gets close to it with many samples
    assert q2[2, 1] < 0.6
    large = pls_regression_simulation(factor_pool, signature, [0.6], [1500], n_repeats=3, n_components=3,
                                      random_state=1)
    assert large['Q2'].mean() == pytest.approx(0.6, abs=0.05)
    assert large['RMSE'].mean() == pytest.approx(np.sqrt(0.4), abs=0.03)


def test_pls_regression_worker_arguments(factor_pool):
    pytest.importorskip('pyChemometrics')
    from power_analysis_simulations.workers import pls_regression_simulation
    signature = np.arange(5)
    weight = np.corrcoef(factor_pool, rowvar=False)[:, 0]
    scree = pls_regression_simulation(factor_pool, signature, [0.6], [60], n_repeats=15, n_components=6,
                                      n_components_criteria='scree', random_state=1)
    assert np.all((scree['Number of Components'] >= 1) & (scree['Number of Components'] <= 6))
    assert scree['Model Significant'].mean() > 0.9

    for modification_type, variables in (('correlation', 0), ('correlation_weighted', 0), ('proportion', 0.2)):
        results = pls_regression_simulation(factor_pool, variables, [0.7], [80], n_repeats=10, n_components=3,
                                            weight=weight, modification_type=modification_type, random_state=0)
        assert results['Model Significant'].mean() > 0.8

    # each combination of effect and sample size has the same result when calculated on its own
    one = pls_regression_simulation(factor_pool, signature, [0.2, 0.5], [30, 50], n_repeats=5, random_state=3)
    part = pls_regression_simulation(factor_pool, signature, [0.2, 0.5], [30, 50], n_repeats=5, random_state=3,
                                     cells=[(1, 0)])
    assert np.array_equal(one['Q2'][1, 0], part['Q2'][1, 0]) and np.all(part['Q2'][0, 0] == 0)

    with pytest.raises(ValueError):
        pls_regression_simulation(factor_pool, signature, [1.0], [30])
    with pytest.raises(ValueError):
        pls_regression_simulation(factor_pool, signature, [0.5], [30], test_set_proportion=0.05)
    with pytest.raises(ValueError):
        pls_regression_simulation(factor_pool, signature, [0.5], [30], n_components_criteria='other')

    # other scalers: Pareto scaling of the variables and unit variance scaling of the outcome
    from pyChemometrics import ChemometricsScaler
    scaled = pls_regression_simulation(factor_pool, signature, [0.6], [80], n_repeats=10, n_components=3,
                                       xscaler=ChemometricsScaler(0.5), yscaler=ChemometricsScaler(1),
                                       random_state=0)
    assert scaled['Model Significant'].mean() > 0.8


def test_power_analysis_pls_regression(factor_pool):
    pytest.importorskip('pyChemometrics')
    assert 'PLS Regression' in power_analysis_types
    # a sample size of 60 with a test set of half that size needs 90 simulated samples
    arguments = dict(model='PLS Regression', simulated_data=factor_pool[:90], n_components=2,
                     variables_to_calculate=[np.arange(5), np.arange(10, 14)], n_repeats=8, random_state=0,
                     test_set_proportion=0.5)
    results = power_analysis(None, [0.1, 0.6], [30, 60], n_jobs=1, **arguments)
    assert len(results) == 2
    assert np.array_equal(results[0]['Test Set Size'], [15, 30])
    assert results[0]['Model Significant'].mean(axis=2)[1, 1] >= results[0]['Model Significant'].mean(axis=2)[0, 0]
    parallel = power_analysis(None, [0.1, 0.6], [30, 60], n_jobs=2, **arguments)
    for one, other in zip(results, parallel):
        for key in ('Model Significant', 'Q2', 'Number of Components'):
            assert np.array_equal(one[key], other[key])
    with pytest.raises(ValueError):
        power_analysis(None, [0.1], [61], n_jobs=1, **arguments)
