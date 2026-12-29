import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_discrete_lyapunov

from zinsmodell.model import reference, solve, system, NKModel, penalty, factor_effects
from zinsmodell.estimate import encode, decode, fit, objective, historical_decomposition
from zinsmodell.forecast import mean_path, psd_sample, forecast_variance_decomposition


@pytest.mark.parametrize("region", ["EA", "US"])
def test_re_equations_and_determinacy(region):
    p = reference(region); s = solve(p)
    A, B = system(p)
    assert sum(np.abs(s.roots) < 1) == 5
    np.testing.assert_allclose(A @ s.policy @ s.transition[:5,:5], B @ s.policy, atol=1e-10)
    np.testing.assert_allclose(s.policy[[3,4,5,6,7]], np.eye(5), atol=1e-10)
    assert np.max(np.abs(np.linalg.eigvals(s.transition))) < 1


def test_reject_indeterminacy():
    p = reference("EA"); p[1] = 1.2
    with pytest.raises(ValueError, match="solution"):
        solve(p)


def test_rate_and_yoy_units():
    s = solve(reference("EA"))
    state = np.array([.1, .03, .02, .4, .5, .6, .7])
    current = s.policy @ state[:5]
    measurement = s.design @ state + s.intercept
    assert measurement[0] == pytest.approx(3 + 4*current[2])
    assert measurement[1] == pytest.approx(100*np.log1p(.02)+current[1]+.4+.6+.7)
    assert measurement[2] == pytest.approx(current[0])
    # The four quarterly steady inflation factors compound to exactly 2%.
    assert 100*np.expm1(4*(np.log1p(.02)/4)) == pytest.approx(2.)


def test_kalman_initial_innovation_covariance():
    p = reference("EA"); s = solve(p)
    P = solve_discrete_lyapunov(s.transition, s.selection@s.state_cov@s.selection.T)
    y = np.tile(s.intercept, (12,1))
    r = NKModel(y).filter(p, cov_type="none")
    np.testing.assert_allclose(r.forecasts[:,0], s.intercept, atol=1e-10)
    np.testing.assert_allclose(r.forecasts_error_cov[:,:,0], s.design@P@s.design.T+s.obs_cov, atol=1e-8)


def test_missing_observation_does_not_break_filter():
    p = reference("US"); s = solve(p)
    y = np.tile(s.intercept,(30,1)); y[12,1] = np.nan
    r = NKModel(y).filter(p,cov_type="none")
    assert np.isfinite(r.llf)
    assert r.filtered_state.shape == (7,30)


def test_forecast_matches_statsmodels_state_propagation():
    p = reference("EA"); s = solve(p)
    obs = pd.DataFrame(np.tile(s.intercept, (40,1)),columns=["rate","inflation","gap"])
    obs.iloc[-1] += [.2,.4,-.1]
    result = NKModel(obs).filter(p,cov_type="none")
    expected = np.asarray(result.get_forecast(8).predicted_mean)
    actual = mean_path(obs,p,{"inflation_target":2.,"horizon":8})
    np.testing.assert_allclose(actual,expected,atol=1e-10)


def test_transform_roundtrip():
    p = reference("EA")
    np.testing.assert_allclose(decode(encode(p)),p,atol=1e-12)


def test_synthetic_estimation_and_forecast():
    rng = np.random.default_rng(130)
    p = reference("EA"); s = solve(p)
    state = np.zeros(7); data=[]
    for t in range(260):
        state = s.transition@state+s.selection@(rng.normal(size=3)*p[5:8])
        data.append(s.intercept+s.design@state+rng.normal(size=3)*p[9:12])
    obs = pd.DataFrame(data[60:],index=pd.period_range("1970Q1",periods=200,freq="Q"),columns=["rate","inflation","gap"])
    config = {"seed":3,"starts":1,"maxiter":200,"inflation_target":2.,"horizon":8}
    result=fit(obs,"EA",config)
    assert result["converged"]
    assert result["objective"] <= objective(NKModel(obs),"EA")(encode(p))+1e-5
    assert result["equation_residual"] < 1e-9
    # Recovery of observable stochastic scale, rather than every weakly identified coefficient.
    estimated=solve(result["params"])
    def var(sol):
        cov=solve_discrete_lyapunov(sol.transition, sol.selection@sol.state_cov@sol.selection.T)
        return np.diag(sol.design@cov@sol.design.T+sol.obs_cov)
    np.testing.assert_allclose(var(estimated),var(s),rtol=.80)
    fc=mean_path(obs,result["params"],config)
    assert fc.shape == (8,3) and np.isfinite(fc).all()
    plus=mean_path(obs,p,config,shock=1)
    minus=mean_path(obs,p,config,shock=-1)
    baseline=mean_path(obs,p,config)
    np.testing.assert_allclose(plus+minus,2*baseline,atol=1e-10)


@pytest.mark.parametrize("region", ["EA", "US"])
def test_structural_shock_signs(region):
    p = reference(region); s = solve(p)
    demand = s.design @ (s.selection[:, 0] * p[5])
    supply = s.design @ (s.selection[:, 1] * p[6])
    policy = s.design @ (s.selection[:, 2] * p[7])
    # Measurement order: annualized rate, YoY inflation, output gap.
    assert demand[1] > 0 and demand[2] > 0
    assert supply[1] > 0 and supply[2] < 0
    assert policy[0] > 0 and policy[1] < 0 and policy[2] < 0


def test_zero_demand_variance_removes_demand_innovations():
    p = reference("EA"); p[5] = 0
    s = solve(p)
    assert s.state_cov[0, 0] == 0
    assert np.all(s.selection[:, 0] * p[5] == 0)


def test_factor_bridge_is_empty_identity_and_routes_only_mapped_shock():
    idx = pd.period_range("2020Q1", periods=4, freq="Q")
    empty, stats = factor_effects(idx)
    np.testing.assert_array_equal(empty, np.zeros((4, 2)))
    assert stats == {}
    factors = pd.DataFrame({"oil": [1., 2., 3., 4.], "vix": [4., 1., 3., 2.]}, index=idx)
    effects, stats = factor_effects(idx, factors, {
        "oil": {"shock": "supply", "coefficient": 2.},
        "vix": {"shock": "demand", "coefficient": -1.},
    })
    oil_only, _ = factor_effects(idx, factors[["oil"]], {
        "oil": {"shock": "supply", "coefficient": 2.}})
    assert np.all(oil_only[:, 0] == 0)
    assert np.any(oil_only[:, 1] != 0)
    assert np.any(effects[:, 0] != 0) and np.any(effects[:, 1] != 0)
    with pytest.raises(ValueError, match="explicit coefficient"):
        factor_effects(idx, factors[["oil"]], {"oil": {"shock": "supply"}})
    reused, _ = factor_effects(idx, factors, {
        "oil": {"shock": "supply", "coefficient": 2.},
        "vix": {"shock": "demand", "coefficient": -1.},
    }, stats)
    np.testing.assert_allclose(reused, effects)
    p = reference("EA"); sol = solve(p)
    obs = pd.DataFrame(np.tile(sol.intercept, (4, 1)), index=idx,
                       columns=["rate", "inflation", "gap"])
    config = {"inflation_target": 2., "horizon": 4}
    plain = mean_path(obs, p, config)
    explicitly_empty = mean_path(obs, p, config, factors=factors,
                                 factor_mapping={})
    np.testing.assert_allclose(plain, explicitly_empty, atol=1e-12)
    mapped_model = NKModel(obs, factors=factors, factor_mapping={
        "oil": {"shock": "supply", "coefficient": 2.},
        "vix": {"shock": "demand", "coefficient": -1.},
    })
    assert np.isfinite(mapped_model.filter(p, cov_type="none").llf)


def test_decomposition_reconstructs_observations_and_fevd_sums():
    rng = np.random.default_rng(27)
    p = reference("US"); sol = solve(p)
    state = np.zeros(7); rows = []
    for _ in range(80):
        state = sol.transition @ state + sol.selection @ (rng.normal(size=3)*p[5:8])
        rows.append(sol.intercept + sol.design @ state + rng.normal(size=3)*p[9:12])
    obs = pd.DataFrame(rows, index=pd.period_range("2000Q1", periods=80, freq="Q"),
                       columns=["rate", "inflation", "gap"])
    config = {"inflation_target": 2., "horizon": 8}
    decomposition, _ = historical_decomposition(obs, p, config)
    np.testing.assert_allclose(decomposition.observed, decomposition.reconstructed,
                               atol=1e-8)
    fevd = forecast_variance_decomposition(obs, p, config)
    sums = fevd.groupby(["horizon", "variable"]).share.sum()
    np.testing.assert_allclose(sums, 1., atol=1e-12)


def test_state_sampling_moments():
    rng=np.random.default_rng(91)
    mean=np.array([1.,2.]); cov=np.array([[.5,.2],[.2,.3]])
    x=psd_sample(rng,mean,cov,50000)
    np.testing.assert_allclose(x.mean(0),mean,atol=.015)
    np.testing.assert_allclose(np.cov(x.T),cov,atol=.015)
