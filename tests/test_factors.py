import numpy as np
import pandas as pd
import io
import pytest

from zinsmodell.factors import (
    FactorPanel, SeriesSpec, _monthly_raw, _parse_download, fit_dynamic_factor,
    identify_oil_shocks,
)
from zinsmodell.backtest import nested_ensemble_predictions
from zinsmodell.cli import check_factor_inputs


def test_release_date_masks_unavailable_observations(tmp_path):
    parsed = tmp_path / "factors_parsed"
    parsed.mkdir()
    pd.DataFrame({
        "date": ["2020-01-31", "2020-02-29"],
        "value": [1.0, 99.0],
        "available_at": ["2020-02-10", "2020-03-10"],
    }).to_csv(parsed / "signal.csv", index=False)
    spec = SeriesSpec("signal", ("US",), "demand", "test", "", {},
                      "M", "level", 1.0, 10, "index")
    vintage = _monthly_raw(tmp_path, spec, "2020-03-01")
    assert vintage.index.tolist() == [pd.Period("2020-01", freq="M")]
    assert vintage.iloc[0] == 1.0


def test_philadelphia_spf_workbook_parser_uses_next_quarter_growth():
    content = io.BytesIO()
    expected = pd.DataFrame({"YEAR": [2024, 2024], "QUARTER": [1, 2],
                             "DRGDP3": [1.7, 2.1], "DRGDP4": [9., 9.]})
    with pd.ExcelWriter(content, engine="openpyxl") as writer:
        expected.to_excel(writer, sheet_name="Mean_Growth", index=False)
    spec = SeriesSpec("us_spf_growth", ("US",), "control", "spf_xlsx",
                      "", {}, "Q", "level", 1., 45, "percent")
    parsed = _parse_download(spec, content.getvalue())
    assert parsed.index.to_period("Q").astype(str).tolist() == ["2024Q1", "2024Q2"]
    np.testing.assert_allclose(parsed.to_numpy(), [1.7, 2.1])


def test_dynamic_factor_handles_ragged_edge_and_recovers_common_signal():
    rng = np.random.default_rng(31)
    index = pd.period_range("2000-01", periods=140, freq="M")
    common = np.zeros(len(index))
    for t in range(1, len(common)):
        common[t] = .75 * common[t-1] + rng.normal()
    frame = pd.DataFrame({
        "a": common + rng.normal(scale=.25, size=len(index)),
        "b": .8 * common + rng.normal(scale=.30, size=len(index)),
        "c": 1.3 * common + rng.normal(scale=.35, size=len(index)),
    }, index=index)
    frame.loc[index[-8:], "b"] = np.nan
    frame.loc[index[-3:], "c"] = np.nan
    factor, diagnostics = fit_dynamic_factor(frame)
    assert np.isfinite(factor).all()
    assert abs(np.corrcoef(factor, common)[0, 1]) > .85
    assert diagnostics["columns"] == ["a", "b", "c"]


def test_oil_module_produces_distinct_standardized_shocks():
    rng = np.random.default_rng(77)
    index = pd.period_range("1990-01", periods=220, freq="M")
    innovations = rng.normal(scale=.015, size=(len(index), 4))
    levels = np.exp(np.cumsum(innovations, axis=0) + np.array([4., 8., 5., 9.]))
    raw = {name: pd.Series(levels[:, j], index=index)
           for j, name in enumerate(["price", "production", "activity", "stocks"])}
    shocks = identify_oil_shocks(raw, lags=2, draws=1500, seed=8)
    assert list(shocks) == ["oil_demand", "oil_supply"]
    assert len(shocks) == len(index) - 3
    np.testing.assert_allclose(shocks.mean(), 0., atol=1e-10)
    np.testing.assert_allclose(shocks.std(ddof=0), 1., atol=1e-10)
    assert abs(shocks.corr().iloc[0, 1]) < .95


def test_oil_module_retains_rotation_uncertainty():
    rng = np.random.default_rng(78)
    index = pd.period_range("1990-01", periods=220, freq="M")
    innovations = rng.normal(scale=.015, size=(len(index), 4))
    levels = np.exp(np.cumsum(innovations, axis=0) + np.array([4., 8., 5., 9.]))
    raw = {name: pd.Series(levels[:, j], index=index)
           for j, name in enumerate(["price", "production", "activity", "stocks"])}
    shocks, bands, diagnostics = identify_oil_shocks(
        raw, lags=2, draws=1500, seed=9, return_distribution=True)
    assert diagnostics["accepted_rotations"] >= 20
    assert diagnostics["sign_horizon_months"] == 1
    assert set(bands) == {"oil_demand_p16", "oil_demand_p50", "oil_demand_p84",
                          "oil_supply_p16", "oil_supply_p50", "oil_supply_p84"}
    assert (bands.oil_supply_p84 >= bands.oil_supply_p16).all()


def test_market_curve_is_separate_and_interpolated():
    months = pd.period_range("2023-01", periods=3, freq="M")
    policy = pd.DataFrame({
        "us_yield_3m": [3., 3.1, 3.2], "us_yield_6m": [3.2, 3.3, 3.4],
        "us_yield_1y": [3.4, 3.5, 3.6], "us_yield_2y": [3.8, 3.9, 4.0],
    }, index=months)
    panel = FactorPanel("US", "2023-03-31", pd.DataFrame(index=months),
                        pd.DataFrame(index=months), pd.DataFrame(),
                        pd.DataFrame(index=months), policy,
                        pd.DataFrame(index=months), {})
    path = panel.market_path(8)
    np.testing.assert_allclose(path[[0, 1, 3, 7]], [3.2, 3.4, 3.6, 4.0])


def test_saved_factor_states_guard_a_trained_fit(tmp_path):
    months = pd.period_range("2023-01", periods=6, freq="M")
    quarterly = pd.DataFrame({"demand_factor": [0.2, 0.4],
                              "supply_factor": [-0.1, 0.3]},
                             index=pd.period_range("2023Q1", periods=2, freq="Q"))
    monthly = pd.DataFrame({"demand_factor": np.arange(6.),
                            "supply_factor": -np.arange(6.)}, index=months)
    panel = FactorPanel("US", "2023-06-30", pd.DataFrame(index=months),
                        monthly, quarterly, pd.DataFrame(index=months),
                        pd.DataFrame(index=months), pd.DataFrame(index=months), {})
    panel.save(tmp_path)
    check_factor_inputs(tmp_path, panel)
    changed = FactorPanel("US", "2023-06-30", pd.DataFrame(index=months),
                          monthly.copy(), quarterly.copy(), pd.DataFrame(index=months),
                          pd.DataFrame(index=months), pd.DataFrame(index=months), {})
    changed.monthly_factors.iloc[-1, 0] += 0.01
    with pytest.raises(ValueError, match="Factor inputs changed"):
        check_factor_inputs(tmp_path, changed)


def test_nested_ensemble_never_uses_current_target():
    rows = []
    for i in range(10):
        for model, prediction in [("NK", 1.0 + .1*i),
                                  ("market_curve", 1.2 + .05*i)]:
            rows.append({"origin": f"20{i:02d}Q1", "target": f"20{i:02d}Q2",
                         "horizon": 1, "model": model, "variable": "rate",
                         "actual": 1.15 + .06*i, "prediction": prediction,
                         "error": prediction-(1.15+.06*i),
                         "nk_converged": True, "low_rate_target": False})
    frame = pd.DataFrame(rows)
    first = nested_ensemble_predictions(frame)
    frame.loc[frame.origin == "2009Q1", "actual"] = 1000.
    second = nested_ensemble_predictions(frame)
    a = first.query("model == 'ensemble' and origin == '2009Q1'").prediction.iloc[0]
    b = second.query("model == 'ensemble' and origin == '2009Q1'").prediction.iloc[0]
    assert a == b
    assert first.query("model == 'ensemble'").origin.min() == "2008Q1"
