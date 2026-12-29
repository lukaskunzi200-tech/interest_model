"""Explicit, restartable workflow: fetch → train → backtest → forecast → report."""
import argparse
from datetime import date
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import fetch, snapshot, base_panel, observations, latest_table
from .estimate import fit, save_fit
from .forecast import forecast, mean_path
from .backtest import backtest
from .factors import build_factor_panel, fit_with_factors
from .forecast import ensemble_weights
from .report import create_report
from .v4 import (backtest_v4, block_stability_diagnostics, build_realtime_panel,
                 ensemble_weights_v4, evaluate_release_gates, fit_structural_v4,
                 forecast_v4, quarter_end_observations, scenario_forecasts_v4,
                 write_candidate_summary)


def load_config(root):
    return json.loads((root/"config.json").read_text())


def context(root, config, region, inflation="cpi"):
    folder = snapshot(root)
    manifest = json.loads((folder/"manifest.json").read_text())
    # An archived vintage has its own observation cutoff; never silently extend it.
    if manifest["as_of"] != config["as_of"]:
        raise ValueError("Config as_of differs from snapshot: fetch again or restore the snapshot config")
    base = base_panel(folder, region, config["as_of"], inflation)
    return folder, base, observations(base, config)


def load_checked_fit(folder, obs, config):
    fit_result = json.loads((folder/"fit.json").read_text())
    saved = pd.read_csv(folder/"observations.csv", index_col=0)
    if list(saved.index) != list(obs.index.astype(str)) or not np.allclose(saved.to_numpy(), obs.to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-9):
        raise ValueError("Training observations changed; run train before forecasting")
    run = json.loads((folder/"run.json").read_text())
    for key in ["start", "inflation_target", "trend", "factor_model"]:
        if run["config"][key] != config[key]:
            raise ValueError(f"Training configuration changed: {key}; retrain")
    return fit_result


def check_factor_inputs(folder, panel):
    """Refuse to combine a stored structural fit with changed DFM states."""
    for filename, current in [
        ("factor_indices_monthly.csv", panel.monthly_factors),
        ("factor_indices_quarterly.csv", panel.quarterly_factors),
    ]:
        path = folder / filename
        if not path.exists():
            raise ValueError(f"Missing trained factor artifact {filename}; retrain")
        saved = pd.read_csv(path, index_col=0)
        if (list(saved.index.astype(str)) != list(current.index.astype(str)) or
                list(saved.columns) != list(current.columns) or
                not np.allclose(saved.to_numpy(float), current.to_numpy(float),
                                equal_nan=True, rtol=1e-9, atol=1e-9)):
            raise ValueError("Factor inputs changed since training; retrain before forecasting")


def run_stage(stage, root, config):
    if stage == "fetch":
        print(fetch(root, config["as_of"]), flush=True)
        return
    snap = snapshot(root)
    out = root/"outputs"; out.mkdir(exist_ok=True)
    version_out = out/config.get("output_version", "v2")
    version_out.mkdir(exist_ok=True)
    latest_table(snap, config["as_of"]).to_csv(out/"latest_observations.csv", index=False)
    if stage == "report":
        create_report(root, config, snap)
        print(version_out/"ERGEBNISSE.md", flush=True)
        return
    if stage == "v4":
        panels, fits = [], []
        for region in config["regions"]:
            panel = build_realtime_panel(region, config["as_of"], "strict",
                                          root=root, snapshot_path=snap,
                                          config=config)
            obs = quarter_end_observations(snap, region, config["as_of"], config)
            result = fit_structural_v4(obs, panel, "quarter_end", config=config)
            region_out = out / "v4_candidate" / region
            panel.save(region_out)
            obs.to_csv(region_out / "observations_quarter_end.csv", index_label="quarter")
            save_fit(region_out, obs, result, config,
                     factors=panel.quarterly_factors.reindex(obs.index))
            scenario_forecasts_v4(obs, result, panel, config).to_csv(
                region_out / "scenario_forecast.csv", index=False)
            weights_path = region_out / "ensemble_weights.json"
            weights = json.loads(weights_path.read_text()) if weights_path.exists() else {}
            forecast_v4(obs, result, panel, config,
                        ensemble_weights=weights).to_csv(
                region_out / "forecast_standalone.csv", index=False)
            panels.append(panel); fits.append(result)
            print(f"v4: {region}, converged={result['converged']}, mapping={result['factor_mapping']}", flush=True)
        metrics_path = out / "v4_candidate" / "backtest_metrics.csv"
        block_path = out / "v4_candidate" / "block_stability.csv"
        density_paths = [out/"v4_candidate"/r/"backtest"/"density_scores.csv"
                         for r in config["regions"]]
        metrics = pd.read_csv(metrics_path) if metrics_path.exists() else None
        blocks = pd.read_csv(block_path) if block_path.exists() else None
        densities = (pd.concat([pd.read_csv(path) for path in density_paths], ignore_index=True)
                     if all(path.exists() for path in density_paths) else None)
        gates = evaluate_release_gates(metrics, fits, panels, blocks, densities)
        path = write_candidate_summary(root, panels, fits, gates)
        print(path, flush=True)
        return
    if stage == "v4-backtest":
        metric_frames, density_frames, panels, prediction_frames = [], [], [], []
        for region in config["regions"]:
            predictions, metrics, densities = backtest_v4(snap, region, config)
            folder = out / "v4_candidate" / region / "backtest"
            folder.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(folder / "predictions.csv", index=False)
            metrics.to_csv(folder / "metrics.csv", index=False)
            densities.to_csv(folder / "density_scores.csv", index=False)
            metric_frames.append(metrics)
            density_frames.append(densities)
            prediction_frames.append(predictions)
            panels.append(build_realtime_panel(region, config["as_of"], "strict",
                                                root=root, snapshot_path=snap,
                                                config=config))
            print(f"v4-backtest: {region}, origins={predictions.origin.nunique()}", flush=True)
        combined_metrics = pd.concat(metric_frames, ignore_index=True)
        combined_density = pd.concat(density_frames, ignore_index=True)
        combined_metrics.to_csv(out / "v4_candidate" / "backtest_metrics.csv", index=False)
        block_tests = pd.concat([block_stability_diagnostics(p) for p in panels],
                                ignore_index=True)
        block_tests.to_csv(out / "v4_candidate" / "block_stability.csv", index=False)
        fits = [json.loads((out/"v4_candidate"/r/"structural_fit.json").read_text())
                for r in config["regions"]]
        for region, panel, result, predictions in zip(
                config["regions"], panels, fits, prediction_frames):
            weights = ensemble_weights_v4(predictions, as_of=config["as_of"])
            folder = out / "v4_candidate" / region
            (folder / "ensemble_weights.json").write_text(
                json.dumps(weights, indent=2), encoding="utf-8")
            obs = quarter_end_observations(snap, region, config["as_of"], config)
            forecast_v4(obs, result, panel, config,
                        ensemble_weights=weights).to_csv(
                            folder / "forecast_standalone.csv", index=False)
        gates = evaluate_release_gates(combined_metrics, fits, panels, block_tests,
                                       combined_density)
        write_candidate_summary(root, panels, fits, gates)
        (out/"v4_candidate"/"backtest_run.json").write_text(json.dumps(
            {"snapshot": str(snap), "config": config, "information_set_version": 2}, indent=2), encoding="utf-8")
        return
    for region in config["regions"]:
        _, base, obs = context(root, config, region)
        folder = version_out/region
        print(f"{stage}: {region} {obs.index[0]}–{obs.index[-1]}, n={len(obs)}", flush=True)
        if stage == "train":
            if config.get("factor_model", {}).get("enabled", False):
                panel = build_factor_panel(snap, region, config["as_of"], config)
                result, baseline = fit_with_factors(obs, region, config, panel)
                factor_values = panel.quarterly_factors.reindex(obs.index)
                save_fit(folder, obs, result, config, factors=factor_values)
                panel.save(folder)
                (folder/"baseline_v2_fit.json").write_text(
                    json.dumps(baseline, indent=2), encoding="utf-8")
            else:
                result = fit(obs, region, config)
                save_fit(folder, obs, result, config)
            (folder/"run.json").write_text(json.dumps({"snapshot": str(snap), "config": config}, indent=2))
            print(result["warnings"], flush=True)
        elif stage == "backtest":
            backtest(base, region, config, folder/"backtest", snapshot=snap)
        elif stage == "forecast":
            result = load_checked_fit(folder, obs, config)
            panel = (build_factor_panel(snap, region, config["as_of"], config)
                     if config.get("factor_model", {}).get("enabled", False) else None)
            if panel is not None:
                check_factor_inputs(folder, panel)
            predictions_path = folder/"backtest"/"predictions.csv"
            weights = (ensemble_weights(pd.read_csv(predictions_path), as_of=config["as_of"])
                       if predictions_path.exists() else {})
            forecast(
                obs, result, config, folder,
                factors=(panel.quarterly_factors.reindex(obs.index) if panel else None),
                future_factor_paths=(panel.future_factor_paths(obs.index[-1], config["horizon"])
                                     if panel else None),
                policy_benchmarks=(panel.market_path(config["horizon"]) if panel else None),
                fitted_ensemble_weights=weights)
            (folder/"ensemble_weights.json").write_text(
                json.dumps(weights, indent=2), encoding="utf-8")
        elif stage == "robustness":
            result = load_checked_fit(folder, obs, config)
            panel = (build_factor_panel(snap, region, config["as_of"], config)
                     if config.get("factor_model", {}).get("enabled", False) else None)
            if panel is not None:
                check_factor_inputs(folder, panel)
            variants = [("sigma_0.5", .5, 1., config, base), ("sigma_2", 2., 1., config, base), ("regularization_half", 1., .5, config, base), ("regularization_double", 1., 2., config, base)]
            ct = json.loads(json.dumps(config)); ct["trend"]["slope_sd"] *= 2
            variants.append(("trend_more_flexible", 1., 1., ct, base))
            if region == "US":
                _, bp, _ = context(root, config, region, "pce")
                variants.append(("PCE_instead_of_CPI", 1., 1., config, bp))
            rows = []
            baseline_factors = (panel.quarterly_factors.reindex(obs.index)
                                if panel is not None else None)
            baseline = mean_path(
                obs, result["params"], config, factors=baseline_factors,
                factor_mapping=result.get("factor_mapping"),
                factor_stats=result.get("factor_stats"),
                future_factor_paths=(panel.future_factor_paths(
                    obs.index[-1], config["horizon"]) if panel is not None else None))
            rows.append({"variant":"baseline", "converged":result["converged"], "rate_h2":baseline[1,0], "rate_h4":baseline[3,0], "rate_h8":baseline[7,0], "objective":result["objective"]})
            for name, sigma, pw, c, b in variants:
                oo = observations(b, c)
                if panel is not None:
                    rr, _ = fit_with_factors(oo, region, c, panel,
                                             warm=result["params"], starts=10,
                                             sigma=sigma, penalty_weight=pw)
                    if not rr["converged"]:
                        rr, _ = fit_with_factors(
                            oo, region, c, panel, warm=result["params"],
                            starts=10, maxiter=1000, sigma=sigma,
                            penalty_weight=pw)
                    factor_values = panel.quarterly_factors.reindex(oo.index)
                else:
                    rr = fit(oo, region, c, warm=result["params"], starts=4,
                             sigma=sigma, penalty_weight=pw)
                    factor_values = None
                ff = mean_path(oo, rr["params"], c, sigma=sigma,
                               factors=factor_values,
                               factor_mapping=rr.get("factor_mapping"),
                               factor_stats=rr.get("factor_stats"),
                               future_factor_paths=(panel.future_factor_paths(
                                   oo.index[-1], c["horizon"]) if factor_values is not None else None))
                save_fit(folder/"sensitivity"/name, oo, rr, c, factors=factor_values)
                rows.append({"variant":name, "converged":rr["converged"], "rate_h2":ff[1,0], "rate_h4":ff[3,0], "rate_h8":ff[7,0], "objective":rr["objective"]})
                print(region, name, rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(folder/"sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Thesis-basiertes Zinsmodell")
    parser.add_argument("command", choices=["fetch","train","backtest","forecast","robustness","report","v4","v4-backtest","all"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--as-of", help="Observation cutoff YYYY-MM-DD; defaults to archived config")
    args = parser.parse_args()
    config = load_config(args.root)
    if args.as_of:
        config["as_of"] = args.as_of
        # Persist an explicit cutoff change so later stages consume the same data.
        (args.root/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    stages = ["fetch","train","backtest","forecast","robustness","report"] if args.command == "all" else [args.command]
    for stage in stages:
        run_stage(stage, args.root, config)


if __name__ == "__main__":
    main()
