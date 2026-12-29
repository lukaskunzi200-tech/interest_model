"""Demand/supply scenarios, uncertainty and diagnostic decompositions."""
import json

import numpy as np
import pandas as pd

from .model import NKModel, SHOCK_NAMES, factor_effects, solve
from .estimate import uncertainty


def _future_effects(obs, horizon, factor_mapping=None, factor_stats=None,
                    future_factor_paths=None):
    if not factor_mapping:
        return np.zeros((horizon, 2))
    quarters = pd.period_range(obs.index[-1] + 1, periods=horizon, freq="Q")
    return factor_effects(quarters, future_factor_paths, factor_mapping, factor_stats)[0]


def mean_path(obs, p, config, horizon=None, sigma=1., shocks=None,
              factors=None, factor_mapping=None, factor_stats=None,
              future_factor_paths=None, shock=None):
    """Conditional mean path; ``shock`` is a legacy alias for a supply impulse."""
    horizon = horizon or config["horizon"]
    if shock is not None:
        if shocks is not None:
            raise ValueError("Use either shocks or legacy shock, not both")
        shocks = {"supply": shock}
    shocks = dict(shocks or {})
    unknown = sorted(set(shocks) - set(SHOCK_NAMES))
    if unknown:
        raise ValueError("Unknown shock scenario: " + ", ".join(unknown))
    s = solve(p, config["inflation_target"], sigma)
    m = NKModel(obs, config["inflation_target"], sigma, factors,
                factor_mapping, factor_stats)
    res = m.filter(p, cov_type="none")
    state = res.filtered_state[:, -1].copy()
    effects = _future_effects(obs, horizon, factor_mapping, m.factor_stats,
                              future_factor_paths)
    means = []
    for h in range(horizon):
        state = s.transition @ state
        state[:2] += effects[h]
        if h == 0:
            for j, name in enumerate(SHOCK_NAMES):
                state[j] += float(shocks.get(name, 0.)) * p[5+j]
        means.append(s.intercept + s.design @ state)
    return np.array(means)


def psd_sample(rng, mean, cov, size):
    val, vec = np.linalg.eigh((cov+cov.T)/2)
    if val.min() < -1e-7:
        raise ValueError("State covariance not positive semidefinite")
    return mean + rng.normal(size=(size, len(mean))) @ (
        vec*np.sqrt(np.maximum(val, 0))).T


def forecast_variance_decomposition(obs, p, config, sigma=1., factors=None,
                                    factor_mapping=None, factor_stats=None):
    """Conditional forecast-error variance by shock, state and measurement."""
    sol = solve(p, config["inflation_target"], sigma)
    model = NKModel(obs, config["inflation_target"], sigma, factors,
                    factor_mapping, factor_stats)
    result = model.filter(p, cov_type="none")
    state_component = result.filtered_state_cov[:, :, -1]
    shock_components = [np.zeros((7, 7)) for _ in SHOCK_NAMES]
    rows = []
    for h in range(1, config["horizon"]+1):
        state_component = sol.transition @ state_component @ sol.transition.T
        for j in range(3):
            shock_components[j] = (
                sol.transition @ shock_components[j] @ sol.transition.T
                + np.outer(sol.selection[:, j], sol.selection[:, j]) * sol.state_cov[j, j]
            )
        for variable_index, variable in enumerate(obs.columns):
            d = sol.design[variable_index]
            parts = {SHOCK_NAMES[j]: float(d @ shock_components[j] @ d)
                     for j in range(3)}
            parts["state_uncertainty"] = float(d @ state_component @ d)
            parts["measurement"] = float(sol.obs_cov[variable_index, variable_index])
            total = sum(parts.values())
            for component, variance in parts.items():
                rows.append({"horizon": h, "variable": variable,
                             "component": component, "variance": variance,
                             "share": variance/total if total > 0 else np.nan,
                             "total_variance": total})
    return pd.DataFrame(rows)


def synthetic_identification(p, config, sigma=1., length=320):
    """Check state recovery at known parameters on deterministic synthetic data."""
    sol = solve(p, config["inflation_target"], sigma)
    rng = np.random.default_rng(config["seed"] + 918)
    state = np.zeros(7); states, values = [], []
    for _ in range(length + 80):
        innovations = rng.normal(size=3) * p[5:8]
        state = sol.transition @ state + sol.selection @ innovations
        states.append(state.copy())
        values.append(sol.intercept + sol.design @ state
                      + rng.normal(size=3) * p[9:12])
    states = np.asarray(states[80:]); values = np.asarray(values[80:])
    frame = pd.DataFrame(values, columns=["rate", "inflation", "gap"])
    smoothed = NKModel(frame, config["inflation_target"], sigma).smooth(
        p, cov_type="none").smoothed_state.T
    recovery = {}
    for j, name in enumerate(SHOCK_NAMES[:2]):
        recovery[name] = {
            "correlation": float(np.corrcoef(states[:, j], smoothed[:, j])[0, 1]),
            "sign_accuracy": float(np.mean(np.sign(states[:, j]) == np.sign(smoothed[:, j]))),
        }
    recovery["estimated_cross_correlation"] = float(
        np.corrcoef(smoothed[:, 0], smoothed[:, 1])[0, 1])
    return recovery


def impulse_responses(p, config, sigma=1., horizon=12):
    """Responses to one-standard-deviation structural innovations."""
    sol = solve(p, config["inflation_target"], sigma)
    rows = []
    for j, shock in enumerate(SHOCK_NAMES):
        state = sol.selection[:, j] * p[5+j]
        for h in range(1, horizon+1):
            response = sol.design @ state
            for k, variable in enumerate(["rate", "inflation", "gap"]):
                rows.append({"shock": shock, "horizon": h,
                             "variable": variable, "response": response[k]})
            state = sol.transition @ state
    return pd.DataFrame(rows)


def ensemble_weights(predictions, as_of=None):
    """Training-only convex weight for structural and market rate paths."""
    if predictions is None or len(predictions) == 0:
        return {}
    if as_of is not None:
        from .data import completed_prediction_history
        predictions = completed_prediction_history(predictions, as_of)
        if predictions.empty:
            return {}
    data = predictions[(predictions.variable == "rate") &
                       predictions.model.isin(["NK", "market_curve"])]
    wide = data.pivot_table(index=["origin", "target", "horizon"],
                            columns="model", values=["actual", "prediction"])
    weights = {}
    for horizon, group in wide.groupby(level="horizon"):
        if not {("prediction", "NK"), ("prediction", "market_curve")} <= set(wide.columns):
            continue
        actual = group[("actual", "NK")].to_numpy(float)
        nk = group[("prediction", "NK")].to_numpy(float)
        market = group[("prediction", "market_curve")].to_numpy(float)
        valid = np.isfinite(actual) & np.isfinite(nk) & np.isfinite(market)
        delta = nk[valid] - market[valid]
        denominator = float(delta @ delta)
        if valid.sum() < 8 or denominator <= 1e-12:
            continue
        weight = float(np.clip(delta @ (actual[valid] - market[valid]) /
                               denominator, 0., 1.))
        weights[int(horizon)] = {"nk": weight, "market": 1. - weight,
                                 "training_observations": int(valid.sum())}
    return weights


def forecast(obs, result, config, folder, factors=None, future_factor_paths=None,
             policy_benchmarks=None, fitted_ensemble_weights=None):
    p = np.array(result["params"]); sigma = result["sigma"]
    mapping, stats = result.get("factor_mapping"), result.get("factor_stats")
    draws, diagnostics = uncertainty(obs, result, config, factors)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "mcmc_chains.npz",
                        u=np.array(diagnostics.pop("chains_u")))
    pd.DataFrame(draws, columns=result["names"]).to_csv(
        folder / "parameter_draws.csv", index=False)
    (folder / "uncertainty.json").write_text(json.dumps(diagnostics, indent=2))
    rng = np.random.default_rng(config["seed"]+42)
    n, horizon = config["paths_per_draw"], config["horizon"]
    effects = _future_effects(obs, horizon, mapping, stats, future_factor_paths)
    paths, observed_paths = [], []
    for q in draws:
        sol = solve(q, config["inflation_target"], sigma)
        model = NKModel(obs, config["inflation_target"], sigma, factors,
                        mapping, stats)
        filtered = model.filter(q, cov_type="none")
        states = psd_sample(rng, filtered.filtered_state[:, -1],
                            filtered.filtered_state_cov[:, :, -1], n)
        latent, noisy = [], []
        for h in range(horizon):
            states = states @ sol.transition.T
            states[:, :2] += effects[h]
            states[:, :3] += rng.normal(size=(n, 3))*q[5:8]
            y = states @ sol.design.T + sol.intercept
            latent.append(y)
            noisy.append(y + rng.normal(size=(n, 3))*q[9:12])
        paths.append(np.stack(latent, axis=1))
        observed_paths.append(np.stack(noisy, axis=1))
    paths, observed_paths = np.concatenate(paths), np.concatenate(observed_paths)

    scenarios = {
        "baseline": {},
        "demand_plus_1sd": {"demand": 1},
        "demand_minus_1sd": {"demand": -1},
        "supply_plus_1sd": {"supply": 1},
        "supply_minus_1sd": {"supply": -1},
        "demand_plus_supply_plus": {"demand": 1, "supply": 1},
        "demand_plus_supply_minus": {"demand": 1, "supply": -1},
        "demand_minus_supply_plus": {"demand": -1, "supply": 1},
        "demand_minus_supply_minus": {"demand": -1, "supply": -1},
    }
    scenario_paths = {name: mean_path(
        obs, p, config, sigma=sigma, shocks=shocks, factors=factors,
        factor_mapping=mapping, factor_stats=stats,
        future_factor_paths=future_factor_paths)
        for name, shocks in scenarios.items()}
    rows = []
    for j, name in enumerate(obs.columns):
        for h in range(horizon):
            row = {"quarter": str(obs.index[-1]+h+1), "horizon": h+1,
                   "variable": name, "median": np.median(paths[:, h, j])}
            row.update({scenario: values[h, j]
                        for scenario, values in scenario_paths.items()})
            # Compatibility aliases for V1 readers.
            row["cost_push_plus_1sd"] = row["supply_plus_1sd"]
            row["cost_push_minus_1sd"] = row["supply_minus_1sd"]
            for coverage, lo, hi in [(50, .25, .75), (80, .1, .9), (95, .025, .975)]:
                row[f"lower_{coverage}"] = np.quantile(paths[:, h, j], lo)
                row[f"upper_{coverage}"] = np.quantile(paths[:, h, j], hi)
                row[f"observed_lower_{coverage}"] = np.quantile(observed_paths[:, h, j], lo)
                row[f"observed_upper_{coverage}"] = np.quantile(observed_paths[:, h, j], hi)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "forecast.csv", index=False)
    table.to_csv(folder / "scenario_forecast.csv", index=False)
    np.savez_compressed(folder / "simulation_paths.npz",
                        latent=paths, observed=observed_paths)

    forecast_variance_decomposition(
        obs, p, config, sigma, factors, mapping, stats).to_csv(
            folder / "variance_decomposition.csv", index=False)
    impulse_responses(p, config, sigma).to_csv(
        folder / "impulse_responses.csv", index=False)
    baseline_rate = scenario_paths["baseline"][:, 0]
    market = (np.asarray(policy_benchmarks, dtype=float)
              if policy_benchmarks is not None else np.full(horizon, np.nan))
    if len(market) != horizon:
        raise ValueError("policy_benchmarks must contain one value per horizon")
    fitted_ensemble_weights = fitted_ensemble_weights or {}
    policy_rows = []
    for h in range(1, horizon + 1):
        details = fitted_ensemble_weights.get(h, fitted_ensemble_weights.get(str(h), {}))
        has_weight = "nk" in details
        weight = float(details["nk"]) if has_weight else np.nan
        combined = (weight * baseline_rate[h-1] + (1.-weight) * market[h-1]
                    if has_weight and np.isfinite(market[h-1]) else np.nan)
        policy_rows.append({"quarter": str(obs.index[-1] + h), "horizon": h,
                            "structural_nk": baseline_rate[h-1],
                            "market_yield_curve_proxy": market[h-1],
                            "ensemble": combined, "weight_nk": weight,
                            "weight_market": 1.-weight if has_weight else np.nan,
                            "weight_source": ("prior-origin backtests"
                                              if has_weight else "not estimated")})
    pd.DataFrame(policy_rows).to_csv(folder / "policy_forecast.csv", index=False)
    param_corr = np.corrcoef(draws.T)
    cross = [(a, b, float(param_corr[result["names"].index(a),
                                    result["names"].index(b)]))
             for a in ("rho_d", "sd_d") for b in ("rho_s", "sd_s")]
    max_cross = max(abs(x[2]) for x in cross)
    release_reasons = list(result.get("warnings", [])) + list(diagnostics.get("warnings", []))
    if max_cross >= .95:
        release_reasons.append("Demand/supply parameter correlation is at least 0.95")
    identification = {
        "model_version": result.get("model_version"),
        "synthetic_shock_recovery": synthetic_identification(p, config, sigma),
        "posterior_demand_supply_parameter_correlations": [
            {"demand_parameter": a, "supply_parameter": b, "correlation": c}
            for a, b, c in cross],
        "max_abs_demand_supply_parameter_correlation": max_cross,
        "factor_bridge": {"mapping": mapping or {}, "training_stats": stats or {}},
        "release_status": "regular" if not release_reasons else "provisional",
        "release_reasons": release_reasons,
    }
    (folder / "identification.json").write_text(
        json.dumps(identification, indent=2))
    return table
