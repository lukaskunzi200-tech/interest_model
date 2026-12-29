import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zinsmodell.factors import FactorPanel, fit_dynamic_factor
from zinsmodell.v4 import (
    IndicatorSpec, RealtimePanel, bayesian_ridge_direct,
    classify_price_quantity, evaluate_release_gates, release_news,
    residualize_freight, _simplex_weights,
)


def test_release_news_never_uses_current_or_future_value():
    rng = np.random.default_rng(11)
    index = pd.period_range("2000-01", periods=100, freq="M")
    frame = pd.DataFrame({"a": np.cumsum(rng.normal(size=100)),
                          "b": rng.normal(size=100)}, index=index)
    first = release_news(frame, min_train=16)[0]
    changed = frame.copy(); changed.iloc[-1] += 10_000
    second = release_news(changed, min_train=16)[0]
    np.testing.assert_allclose(first.iloc[:-1], second.iloc[:-1], equal_nan=True)
    assert first.iloc[-1].a != second.iloc[-1].a


def test_release_news_handles_quarterly_ragged_series():
    index = pd.period_range("2000-01", periods=180, freq="M")
    values = pd.Series(np.nan, index=index)
    values.iloc[::3] = np.arange(60.)
    raw, robust, _ = release_news(pd.DataFrame({"survey": values}), min_train=12)
    assert raw.survey.notna().sum() > 40
    assert robust.survey.notna().sum() == raw.survey.notna().sum()


def test_weighted_factor_records_and_uses_positive_weights():
    rng = np.random.default_rng(2)
    index = pd.period_range("2000-01", periods=100, freq="M")
    common = rng.normal(size=100)
    frame = pd.DataFrame({"credit": common + rng.normal(size=100),
                          "other": -common + rng.normal(size=100)}, index=index)
    _, stats = fit_dynamic_factor(frame, min_obs=24, series_weights={"credit": 2.})
    assert stats["series_weights"] == {"credit": 2., "other": 1.}


def test_price_quantity_classifier_keeps_insignificant_ambiguous():
    index = pd.period_range("2000-01", periods=130, freq="M")
    background = np.tile([-.5, .5], 60)
    price = pd.Series(np.r_[background, 4., 4., np.zeros(8)], index=index)
    quantity = pd.Series(np.r_[background, 4., -4., np.zeros(8)], index=index)
    result = classify_price_quantity(price, quantity)
    assert result.iloc[120].classification == "demand"
    assert result.iloc[121].classification == "supply"
    assert result.iloc[122].classification == "ambiguous"


def test_freight_residual_is_out_of_sample_at_each_date():
    rng = np.random.default_rng(4)
    index = pd.period_range("2000-01", periods=100, freq="M")
    controls = [pd.Series(rng.normal(size=100), index=index) for _ in range(3)]
    freight = 2*controls[0] - controls[1] + .5*controls[2] + pd.Series(rng.normal(scale=.1,size=100),index=index)
    first = residualize_freight(freight, *controls, min_train=30)
    changed = freight.copy(); changed.iloc[-1] += 100
    second = residualize_freight(changed, *controls, min_train=30)
    np.testing.assert_allclose(first.iloc[:-1], second.iloc[:-1], equal_nan=True)
    assert first.iloc[-1] != second.iloc[-1]


def test_direct_bayesian_ridge_returns_density():
    index = pd.period_range("1990Q1", periods=100, freq="Q")
    x = pd.DataFrame({"x": np.linspace(-2, 2, 100)}, index=index)
    y = pd.Series(2 + .5*x.x, index=index)
    result = bayesian_ridge_direct(x, y, 1)
    assert np.isfinite(result["mean"]) and result["sd"] >= 0 and result["n"] == 99


def test_release_gate_fails_closed_without_vintages_and_backtests():
    panel = RealtimePanel("US", "2024-01-01", *[pd.DataFrame() for _ in range(10)],
                          metadata={"strict_vintage_eligible": False})
    fit = {"joint_estimation": True, "posterior_summary": "regularized joint mode",
           "factor_uncertainty_propagated": False, "converged": True,
           "parameters_near_bounds": []}
    gates = evaluate_release_gates(None, [fit], [panel])
    assert gates["status"] == "candidate" and not gates["passed"]
    assert any("vintage" in reason for reason in gates["reasons"])


def test_convex_ensemble_weights_use_only_supplied_history():
    rows = []
    for i in range(12):
        actual = float(i)
        for model, prediction in (("a", actual), ("b", actual + 2)):
            rows.append({"origin": f"200{i:02d}Q1", "target": f"200{i:02d}Q2",
                         "horizon": 1, "model": model, "actual": actual,
                         "prediction": prediction})
    weights = _simplex_weights(pd.DataFrame(rows), ["a", "b"])
    assert weights["a"] > .99
    assert min(weights.values()) >= 0
    assert sum(weights.values()) == pytest.approx(1.)
