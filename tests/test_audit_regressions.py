"""Regression coverage for the September 2026 audit."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from zinsmodell import data
from zinsmodell.backtest import nested_ensemble_predictions
from zinsmodell.v4 import evaluate_release_gates, _simplex_weights, bayesian_ridge_direct


def test_daily_fred_fetch_roundtrip(tmp_path, monkeypatch):
    class Response:
        content = b'DATE,DFF\n2026-09-10,3.64\n2026-09-11,3.65\n2026-09-15,3.66\n'
        url = 'mock://fred/DFF'
        def raise_for_status(self): pass
    class Session:
        def mount(self, *a, **kw): pass
        def get(self, *a, **kw): return Response()
    monkeypatch.setattr(data, 'SPECS', {'us_effr': data.SPECS['us_effr']})
    monkeypatch.setattr(data.requests, 'Session', Session)
    monkeypatch.setattr('zinsmodell.factors.fetch_factor_data', lambda *a: None)
    folder = data.fetch(tmp_path, '2026-09-14')
    series = data.read_series(folder, 'us_effr')
    assert isinstance(series.index, pd.DatetimeIndex)
    assert len(series) == 2 and series.iloc[-1] == 3.65
    assert data.snapshot(tmp_path) == folder


@pytest.mark.parametrize('region', ['EA', 'US'])
def test_unreleased_core_values_cannot_change_training(region):
    idx = pd.period_range('1995Q1', periods=40, freq='Q')
    base = pd.DataFrame({'rate': 2., 'inflation': 2., 'gdp': 100*np.exp(np.arange(40)*.01)}, index=idx)
    config = {'start': '1999Q1', 'trend': {'cycle_sd': 2., 'level_sd': .05, 'slope_sd': .05}}
    origin = pd.Period('2003Q4')
    first = data.realtime_observations(base, region, config, origin)
    changed = base.copy()
    changed.loc[origin:, ['gdp', 'inflation']] *= 1e5
    if region == 'US': changed.loc[origin:, 'rate'] *= 1e5
    second = data.realtime_observations(changed, region, config, origin)
    pd.testing.assert_frame_equal(first, second)
    assert first.index[-1] == origin
    assert pd.isna(first.iloc[-1].gap) and pd.isna(first.iloc[-1].inflation)
    assert first.iloc[:-1].notna().all().all()
    assert pd.isna(first.iloc[-1].rate) == (region == 'US')


def test_completed_targets_respect_monthly_publication_delay():
    frame = pd.DataFrame({'origin': ['2023Q4', '2023Q4'], 'target': ['2024Q1', '2024Q2']})
    assert data.completed_prediction_history(frame, '2024-04-15').empty
    assert list(data.completed_prediction_history(frame, '2024-05-01').target) == ['2024Q1']


def _predictions():
    rows = []
    for origin in pd.period_range('2000Q1', periods=30, freq='Q'):
        for model, pred in [('NK', 0.), ('market_curve', 1.)]:
            rows.append(dict(origin=str(origin), target=str(origin+8), horizon=8,
                             model=model, prediction=pred, actual=.25, variable='rate',
                             nk_converged=True, low_rate_target=True, error=pred-.25))
    return pd.DataFrame(rows)


def test_v3_ensemble_is_invariant_to_unresolved_future_actuals():
    raw = _predictions()
    origin = '2006Q1'
    first = nested_ensemble_predictions(raw)
    raw.loc[raw.target >= origin, 'actual'] = .99
    second = nested_ensemble_predictions(raw)
    selector = (first.origin == origin) & (first.model == 'ensemble')
    np.testing.assert_allclose(first.loc[selector, 'prediction'], second.loc[selector, 'prediction'])
    assert selector.sum() == 1


def test_v4_weights_are_invariant_to_unresolved_future_actuals():
    raw = _predictions()
    cutoff = pd.Period('2006Q1')
    first = _simplex_weights(data.completed_prediction_history(raw, cutoff), ['NK', 'market_curve'])
    raw.loc[raw.target >= str(cutoff), 'actual'] = .99
    second = _simplex_weights(data.completed_prediction_history(raw, cutoff), ['NK', 'market_curve'])
    assert first == second and first


def _valid_gate_inputs():
    panels = [SimpleNamespace(region=r, metadata={'strict_vintage_eligible': True, 'policy_primary_available': True},
                             price_quantity=pd.DataFrame({'x': [1]})) for r in ('EA', 'US')]
    fits = [dict(region=r, joint_estimation=True, posterior_summary='posterior median',
                 factor_uncertainty_propagated=True, converged=True, parameters_near_bounds=[],
                 architecture=dict.fromkeys(['delayed_supply_passthrough_state', 'slow_rstar_state',
                                             'censored_elb_measurement', 'hierarchical_cross_region_posterior'], True)) for r in ('EA', 'US')]
    metrics = pd.DataFrame([dict(region=r, horizon=h, model=m, rmse=v) for r in ('EA', 'US')
                            for h in (1, 2, 4) for m, v in [('ensemble', .5), ('structural', 1.)]])
    blocks = pd.DataFrame([dict(region=r, block='demand', sign_stability=1., improvement_pct=2.) for r in ('EA', 'US')])
    densities = pd.DataFrame([dict(region=r, horizon=h, crps=.1, log_score=.1,
                                  covered_50=i<10, covered_80=i<16, covered_95=i<19)
                              for r in ('EA', 'US') for h in (1, 2, 4) for i in range(20)])
    return metrics, fits, panels, blocks, densities


def test_complete_valid_evidence_can_pass_gate():
    assert evaluate_release_gates(*_valid_gate_inputs())['passed']


@pytest.mark.parametrize('fault', ['missing_region', 'missing_horizon', 'nan_rmse', 'infinite_rmse',
                                  'nan_density', 'density_region', 'density_horizon', 'density_schema',
                                  'empty_fits', 'empty_panels', 'nan_blocks'])
def test_release_gate_fails_closed(fault):
    metrics, fits, panels, blocks, density = _valid_gate_inputs()
    if fault == 'missing_region': metrics = metrics[metrics.region == 'US']
    if fault == 'missing_horizon': metrics = metrics[metrics.horizon != 4]
    if fault == 'nan_rmse': metrics.loc[0, 'rmse'] = np.nan
    if fault == 'infinite_rmse': metrics.loc[0, 'rmse'] = np.inf
    if fault == 'nan_density': density['crps'] = np.nan
    if fault == 'density_region': density = density[density.region == 'US']
    if fault == 'density_horizon': density = density[density.horizon != 4]
    if fault == 'density_schema': density = density.drop(columns='region')
    if fault == 'empty_fits': fits = []
    if fault == 'empty_panels': panels = []
    if fault == 'nan_blocks': blocks['sign_stability'] = np.nan
    result = evaluate_release_gates(metrics, fits, panels, blocks, density)
    assert not result['passed'] and result['status'] == 'candidate'


def test_direct_prediction_handles_unreleased_last_predictor():
    idx = pd.period_range('1990Q1', periods=100, freq='Q')
    x = pd.DataFrame({'x': np.linspace(-2, 2, 100)}, index=idx)
    y = pd.Series(np.arange(100)/100, index=idx)
    x.iloc[-1] = np.nan
    assert np.isfinite(bayesian_ridge_direct(x, y, 1)['mean'])


def test_backtest_refuses_unversioned_checkpoint(tmp_path):
    from zinsmodell.backtest import backtest
    (tmp_path/'predictions.csv').write_text('origin,target\n2015Q1,2015Q2\n')
    with pytest.raises(ValueError, match='provenance missing'):
        backtest(pd.DataFrame(), 'US', {}, tmp_path)


def test_v4_backtest_passes_masked_core_to_fit(monkeypatch):
    from zinsmodell import v4
    idx = pd.period_range('1999Q1', periods=30, freq='Q')
    truth = pd.DataFrame({'rate':2.,'inflation':2.,'gap':0.}, index=idx)
    masked = truth.iloc[:-1].copy()
    masked.iloc[-1] = np.nan
    calls = []
    def core(*args, origin=None, **kwargs):
        calls.append(origin)
        return truth if origin is None else masked
    monkeypatch.setattr(v4,'quarter_end_observations',core)
    monkeypatch.setattr(v4,'build_realtime_panel',lambda *args, **kw: None)
    def fit(train, *args, **kwargs):
        pd.testing.assert_frame_equal(train, masked)
        return {'converged': True}
    monkeypatch.setattr(v4,'fit_structural_v4',fit)
    monkeypatch.setattr(v4,'forecast_v4',lambda *a, **k: pd.DataFrame([{
        'horizon':1,'structural':2.,'direct':2.,'direct_sd':.2,'market':2.,'survey':np.nan}]))
    predictions, _, _ = v4.backtest_v4('.', 'US', {'as_of':'2026-09-14','backtest_start':str(idx[-2]),'evaluation_horizons':[1]}, max_origins=1)
    assert calls == [None, idx[-2]]
    assert len(predictions) == 3
