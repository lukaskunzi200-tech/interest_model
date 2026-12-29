"""Expanding-window pseudo-out-of-sample evaluation on current revised data."""
import json
import numpy as np
import pandas as pd
from .data import observations, realtime_observations, completed_prediction_history
from .estimate import fit
from .forecast import ensemble_weights, mean_path
from .factors import build_factor_panel, fit_with_factors


def ar1(y, horizon):
    y = np.asarray(y)
    pairs = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    coef = np.linalg.lstsq(np.column_stack([np.ones(pairs.sum()), y[:-1][pairs]]), y[1:][pairs], rcond=None)[0]
    last = np.flatnonzero(np.isfinite(y))[-1]
    result, value = [], y[last]
    for _ in range(len(y)-last-1):
        value = coef[0] + coef[1]*value
    for _ in range(horizon):
        value = coef[0] + coef[1]*value
        result.append(value)
    return np.array(result)


def nested_ensemble_predictions(predictions):
    """Add rate ensembles using weights learned only at earlier origins."""
    raw = predictions[predictions.model != "ensemble"].copy()
    additions = []
    for origin in sorted(raw.origin.unique()):
        weights = ensemble_weights(completed_prediction_history(raw, pd.Period(origin, freq="Q")))
        current = raw[(raw.origin == origin) &
                      raw.model.isin(["NK", "market_curve"]) &
                      (raw.variable == "rate")]
        for (target, horizon), group in current.groupby(["target", "horizon"]):
            values = group.set_index("model")
            if not {"NK", "market_curve"} <= set(values.index) or int(horizon) not in weights:
                continue
            w = weights[int(horizon)]["nk"]
            nk = float(values.loc["NK", "prediction"])
            market = float(values.loc["market_curve", "prediction"])
            actual = float(values.loc["NK", "actual"])
            additions.append({"origin": origin, "target": target,
                              "horizon": int(horizon), "model": "ensemble",
                              "variable": "rate", "actual": actual,
                              "prediction": w*nk+(1.-w)*market,
                              "error": w*nk+(1.-w)*market-actual,
                              "nk_converged": bool(values.loc["NK", "nk_converged"]),
                              "low_rate_target": bool(values.loc["NK", "low_rate_target"])})
    return pd.concat([raw, pd.DataFrame(additions)], ignore_index=True)


def backtest(base, region, config, folder, snapshot=None):
    folder.mkdir(parents=True, exist_ok=True)
    run_path = folder / "run.json"
    run_metadata = {"snapshot": str(snapshot) if snapshot is not None else None,
                    "config": config, "region": region, "information_set_version": 2}
    if run_path.exists():
        previous = json.loads(run_path.read_text())
        if previous != run_metadata:
            raise ValueError(
                "Backtest snapshot or configuration changed; archive the old "
                "backtest directory and rerun")
    elif (folder / "predictions.csv").exists() or (folder / "fits.json").exists():
        raise ValueError("Backtest provenance missing; archive the old backtest directory and rerun")
    run_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    truth = observations(base, config)
    origins = truth.index[(truth.index >= pd.Period(config["backtest_start"])) & (truth.index < truth.index[-1])]
    predictions_path, fits_path = folder / "predictions.csv", folder / "fits.json"
    if predictions_path.exists() and fits_path.exists():
        rows = pd.read_csv(predictions_path).to_dict("records")
        fits = json.loads(fits_path.read_text())
        completed = {pd.Period(x["origin"], freq="Q") for x in rows}
        warm = fits[-1]["params"] if fits else None
    else:
        rows, fits, completed, warm = [], [], set(), None
    for i, origin in enumerate(origins):
        if origin in completed:
            continue
        train = realtime_observations(base, region, config, origin)
        # Never warm-start with a full-sample estimate.
        use_factors = bool(config.get("factor_model", {}).get("enabled", False))
        panel = None
        if use_factors:
            if snapshot is None:
                raise ValueError("Factor backtests require an immutable data snapshot")
            cutoff = origin.end_time.normalize()
            panel = build_factor_panel(snapshot, region, cutoff, config)
            result, baseline_result = fit_with_factors(
                train, region, config, panel, warm=warm,
                starts=int(config.get("backtest_starts", 1)),
                maxiter=config["backtest_maxiter"])
            if not result["converged"]:
                result, baseline_result = fit_with_factors(
                    train, region, config, panel, warm=warm,
                    starts=int(config.get("backtest_retry_starts", 10)),
                    maxiter=int(config.get("backtest_retry_maxiter", 1000)))
        else:
            result = fit(train, region, config, warm=warm,
                         starts=int(config.get("backtest_starts", 1)),
                         maxiter=config["backtest_maxiter"])
            baseline_result = None
        warm = result["params"]
        hmax = min(config["horizon"], truth.index[-1].ordinal-origin.ordinal)
        future = panel.future_factor_paths(origin, hmax) if panel is not None else None
        factor_values = panel.quarterly_factors.reindex(train.index) if panel is not None else None
        nk = mean_path(train, warm, config, hmax, factors=factor_values,
                       factor_mapping=result.get("factor_mapping"),
                       factor_stats=result.get("factor_stats"),
                       future_factor_paths=future)
        v2 = (mean_path(train, baseline_result["params"], config, hmax)
              if baseline_result is not None else None)
        market = panel.market_path(hmax) if panel is not None else None
        ar = np.column_stack([ar1(train[c], hmax) for c in train])
        constant = np.tile(train.ffill().iloc[-1].to_numpy(), (hmax,1))
        for h in config.get("evaluation_horizons", [1, 2, 4, 8]):
            if h > hmax:
                continue
            target = origin+h
            actual = truth.loc[target].to_numpy()
            models = [("NK", nk)]
            if v2 is not None:
                models.append(("V2", v2))
            models.extend([("AR1", ar), ("constant", constant)])
            for model, prediction in models:
                for j, name in enumerate(train):
                    if not np.isfinite(actual[j]):
                        continue
                    rows.append({"origin": str(origin), "target": str(target), "horizon": h, "model": model, "variable": name, "actual": actual[j], "prediction": prediction[h-1,j], "error": prediction[h-1,j]-actual[j], "nk_converged": result["converged"], "low_rate_target": bool(truth.loc[target,"rate"] <= .25)})
            if market is not None and np.isfinite(market[h-1]) and np.isfinite(actual[0]):
                rows.append({"origin": str(origin), "target": str(target),
                             "horizon": h, "model": "market_curve", "variable": "rate",
                             "actual": actual[0], "prediction": market[h-1],
                             "error": market[h-1]-actual[0],
                             "nk_converged": result["converged"],
                             "low_rate_target": bool(truth.loc[target,"rate"] <= .25)})
        fits.append(result)
        print(f"Backtest {region} {i+1}/{len(origins)}: {origin}, converged={result['converged']}", flush=True)
        pd.DataFrame(rows).to_csv(predictions_path, index=False)
        fits_path.write_text(json.dumps(fits, indent=2))
    df = nested_ensemble_predictions(pd.DataFrame(rows))
    df.to_csv(predictions_path, index=False)
    metrics = []
    masks = {"all": np.ones(len(df),bool), "post_2021": df.target >= "2021Q1", "pandemic_2020_2021": (df.target >= "2020Q1") & (df.target <= "2021Q4"), "low_rates": df.low_rate_target}
    for phase, mask in masks.items():
        for (model, variable, horizon), g in df[mask].groupby(["model", "variable", "horizon"]):
            metrics.append({"phase": phase, "model": model, "variable": variable, "horizon": horizon, "n": len(g), "mae": g.error.abs().mean(), "rmse": np.sqrt((g.error**2).mean())})
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    run_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    return df
