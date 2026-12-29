"""V4 candidate: real-time news, two factors, joint structural bridge and gates.

The module deliberately keeps unavailable premium and survey series visible in
the registry.  A current-value snapshot can be used for research, but it does
not pass the strict-vintage release gate merely because release lags are known.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf

from .data import (base_panel, causal_gap, monthly_quarters, read_series,
                   realtime_observations, completed_prediction_history)
from .estimate import decode, encode, fit
from .factors import (DEFAULT_REGISTRY, _monthly_raw, build_factor_panel,
                      fit_dynamic_factor, transform_series)
from .model import BOUNDS, NAMES, NKModel, penalty, solve
from .forecast import mean_path


@dataclass(frozen=True)
class IndicatorSpec:
    name: str
    region: str
    source: str
    series_id: str | None
    frequency: str
    transformation: str
    surprise_model: str
    block: str
    theoretical_sign: int
    unit: str
    release_lag_days: int | None
    vintage_source: str | None = None
    license_status: str = "public"
    production_status: str = "production"
    evidence: str = ""


def _spec(name, region, source, series_id, frequency, transformation, block,
          sign=1, unit="index", lag=None, status="production", vintage=None,
          evidence=""):
    return IndicatorSpec(name, region, source, series_id, frequency,
                         transformation, "causal AR(2) plus lagged block factor",
                         block, sign, unit, lag, vintage, "public", status,
                         evidence)


# Every requested concept has an explicit status. Entries without a stable,
# automatable public history remain challengers and never silently enter a fit.
V4_INDICATORS = (
    _spec("us_real_consumption", "US", "BEA/FRED", "PCEC96", "M", "3m annualized log change", "demand", lag=35),
    _spec("us_retail", "US", "Census/FRED", "RSAFS", "M", "3m annualized log change", "demand", lag=16),
    _spec("us_industrial_production", "US", "FRB/FRED", "INDPRO", "M", "3m annualized log change", "demand", lag=20),
    _spec("us_payrolls", "US", "BLS/FRED", "PAYEMS", "M", "3m annualized log change", "demand", lag=8, vintage="ALFRED"),
    _spec("us_labor_tightness", "US", "BLS/FRED", "JTSJOL/UNEMPLOY", "M", "vacancies / unemployed", "demand", lag=40),
    _spec("us_initial_claims", "US", "DOL/FRED", "ICSA", "W", "log change", "demand", sign=-1, lag=5),
    _spec("us_loan_demand", "US", "Federal Reserve SLOOS", "DRSDCILM", "Q", "level", "demand", lag=35),
    _spec("us_credit_standards", "US", "Federal Reserve SLOOS", "DRTSCILM", "Q", "level, reversed", "demand", sign=-1, lag=35),
    _spec("us_anfci", "US", "Chicago Fed", "ANFCI", "W", "level, reversed", "demand", sign=-1, lag=7),
    _spec("us_ebp", "US", "Federal Reserve Board", "EBP", "M", "level, reversed", "demand", sign=-1, lag=5),
    _spec("ea_retail", "EA", "Eurostat", "sts_trtu_m", "M", "3m annualized log change", "demand", lag=35),
    _spec("ea_industrial_production", "EA", "Eurostat", "sts_inpr_m", "M", "3m annualized log change", "demand", lag=45),
    _spec("ea_unemployment", "EA", "Eurostat", "une_rt_m", "M", "change, reversed", "demand", sign=-1, lag=35),
    _spec("ea_vacancy_unemployment", "EA", "Eurostat", "jvs_q_nace2/une_nb_m", "Q", "vacancies / unemployed", "demand", lag=75, status="challenger"),
    _spec("ea_labour_limiting_production", "EA", "European Commission BCS", None, "Q", "release surprise", "demand", lag=1, status="challenger"),
    _spec("ea_loan_demand", "EA", "ECB BLS", "BLS", "Q", "level", "demand", lag=20),
    _spec("ea_credit_standards", "EA", "ECB BLS", "BLS", "Q", "level, reversed", "demand", sign=-1, lag=20),
    _spec("ea_ciss", "EA", "ECB", "CISS", "W", "level, reversed", "demand", sign=-1, lag=2),
    _spec("oil_supply", "ALL", "EIA/Dallas Fed", "sign-restricted oil VAR", "M", "structural innovation", "supply", lag=70),
    _spec("gscpi", "ALL", "New York Fed", "GSCPI", "M", "level", "supply", lag=5),
    _spec("freight_supply_news", "ALL", "public shipping panel", None, "M", "demand/fuel/capacity residual", "supply", lag=30, status="challenger"),
    _spec("food_prices", "ALL", "IMF primary commodity prices", "PFOODINDEXM", "M", "3m annualized log change", "supply", lag=10),
    _spec("ea_gas", "EA", "World Bank", "European gas", "M", "3m annualized log change", "supply", lag=15),
    _spec("ea_electricity_wholesale", "EA", "ENTSO-E", None, "D", "demand-adjusted change", "supply", lag=2, status="challenger"),
    _spec("ea_ppi_energy", "EA", "Eurostat", "sts_inppd_m energy", "M", "3m annualized log change", "supply", lag=45),
    _spec("ea_ppi_intermediate", "EA", "Eurostat", "sts_inppd_m intermediate", "M", "3m annualized log change", "supply", lag=45),
    _spec("us_import_prices_nonfuel", "US", "BLS", None, "M", "3m annualized log change", "supply", lag=15, status="challenger"),
    _spec("us_trimmed_mean_pce", "US", "Dallas Fed/FRED", "PCETRIM12M159SFRBDAL", "M", "level", "persistence", lag=30),
    _spec("us_median_cpi", "US", "Cleveland Fed/FRED", "MEDCPIM158SFRBCLE", "M", "level", "persistence", lag=15),
    _spec("us_cie", "US", "Federal Reserve Board", "CIE", "Q", "level", "expectations", lag=17, status="challenger", vintage="quarterly releases revise history"),
    _spec("us_eci_wages", "US", "BLS/FRED", "ECIWAG", "Q", "year-over-year log change", "persistence", lag=35),
    _spec("us_rstar", "US", "Federal Reserve Board", "real-time global longer-run neutral rate", "H", "last released level", "rstar_control", lag=35, vintage="monthly archived releases"),
    _spec("ea_rstar", "EA", "Federal Reserve Board", "real-time global longer-run neutral rate", "H", "last released level", "rstar_control", lag=35, vintage="monthly archived releases"),
    _spec("us_inflation_shock_momentum", "US", "San Francisco Fed", "ISMI", "M", "published component momentum", "persistence", lag=35, status="challenger", vintage="causal reconstruction required"),
    _spec("us_new_tenant_rent", "US", "BLS", None, "Q", "growth and new-existing spread", "housing", lag=45, status="challenger"),
    _spec("ea_pcci", "EA", "ECB", "PCCI", "M", "level", "persistence", lag=35, status="challenger", vintage="causal reconstruction required"),
    _spec("ea_pccix", "EA", "ECB", "PCCIx", "M", "level", "persistence", lag=35, status="challenger", vintage="causal reconstruction required"),
    _spec("us_policy_futures", "US", "CME/FRED adapter", None, "D", "quarter-end expected policy rate", "policy_benchmark", lag=0, status="adapter_required"),
    _spec("ea_ois", "EA", "ECB/market adapter", None, "D", "quarter-end expected DFR", "policy_benchmark", lag=0, status="adapter_required"),
    _spec("us_policy_survey", "US", "NY Fed SME/SPF/SEP adapter", None, "Q", "median and distribution", "survey_benchmark", lag=None, status="adapter_required"),
    _spec("ea_policy_survey", "EA", "ECB SMA adapter", None, "Q", "median and distribution", "survey_benchmark", lag=None, status="adapter_required"),
    _spec("vix", "ALL", "Cboe/FRED", "VIXCLS", "D", "innovation", "diagnostic", lag=0, status="diagnostic"),
)


def indicator_catalog(region: str) -> pd.DataFrame:
    rows = [asdict(s) for s in V4_INDICATORS if s.region in (region, "ALL")]
    return pd.DataFrame(rows)


def _expanding_scale(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 8:
        return 0., 1.
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(values)) or 1.
    return center, scale


def release_news(frame: pd.DataFrame, lags: int = 2, min_train: int = 24,
                 nu: float = 7.) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Causal releases minus an AR forecast augmented by the lagged block mean.

    The Student-t score bounds the influence of crisis releases but preserves
    the unshrunk surprise in ``raw``. No estimate at t uses values at t or later.
    """
    x = frame.astype(float)
    raw = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    robust = raw.copy()
    # The block signal at k uses only the distribution known before k.  It is
    # then lagged once in the release forecast for k+1.
    past_mean = x.expanding(min_periods=8).mean().shift(1)
    past_scale = x.expanding(min_periods=8).std(ddof=0).shift(1)
    common = ((x - past_mean) / past_scale).replace([np.inf, -np.inf], np.nan).mean(axis=1)
    diagnostics = {"nu": nu, "lags": lags, "min_train": min_train,
                   "method": "expanding AR plus lagged cross-series block factor"}
    dimension = lags + 2
    for column_number, column in enumerate(x):
        cross = np.zeros((dimension, dimension)); moment = np.zeros(dimension)
        count = 0; prior_values = []
        for t in range(len(x)):
            actual = x.iloc[t, column_number]
            if not np.isfinite(actual):
                continue
            if len(prior_values) < lags:
                prior_values.append(float(actual))
                continue
            # Lags refer to prior releases, which is essential for quarterly
            # surveys stored in a monthly ragged-edge panel.
            lag_values = np.asarray(prior_values[-lags:][::-1])
            block_lag = common.iloc[t-1]
            design = np.r_[1., lag_values, 0. if not np.isfinite(block_lag) else block_lag]
            if count >= min_train - lags:
                ridge = np.eye(dimension) * 1e-4; ridge[0, 0] = 0.
                coef = np.linalg.solve(cross + ridge, moment)
                surprise = float(actual - design @ coef)
                prior = raw.iloc[:t, column_number].to_numpy()
                center, scale = _expanding_scale(prior)
                zscore = (surprise - center) / scale
                weight = np.sqrt((nu + 1.) / (nu + zscore * zscore))
                raw.iat[t, column_number] = surprise
                robust.iat[t, column_number] = zscore * weight
            # Add the current release only after its forecast was evaluated.
            cross += np.outer(design, design)
            moment += design * actual
            count += 1
            prior_values.append(float(actual))
    return raw, robust, diagnostics


def classify_price_quantity(price_news: pd.Series, quantity_news: pd.Series,
                            window: int = 120, threshold: float = 1.96) -> pd.DataFrame:
    """Rolling sign classification; insignificant pairs remain ambiguous."""
    aligned = pd.concat({"price": price_news, "quantity": quantity_news}, axis=1)
    rows = []
    for i, (date, row) in enumerate(aligned.iterrows()):
        history = aligned.iloc[max(0, i-window):i]
        ps = history.price.std(ddof=1); qs = history.quantity.std(ddof=1)
        pz = row.price / ps if np.isfinite(ps) and ps > 0 else np.nan
        qz = row.quantity / qs if np.isfinite(qs) and qs > 0 else np.nan
        label = "ambiguous"
        if np.isfinite(pz) and np.isfinite(qz) and abs(pz) >= threshold and abs(qz) >= threshold:
            label = "demand" if np.sign(pz) == np.sign(qz) else "supply"
        rows.append({"date": date, "price_z": pz, "quantity_z": qz,
                     "classification": label})
    return pd.DataFrame(rows).set_index("date")


def residualize_freight(freight: pd.Series, global_activity: pd.Series,
                        fuel_cost: pd.Series, capacity: pd.Series,
                        min_train: int = 60) -> pd.Series:
    """Expanding-window freight innovation net of demand, fuel and capacity."""
    data = pd.concat([freight, global_activity, fuel_cost, capacity], axis=1).astype(float)
    result = pd.Series(np.nan, index=data.index, name="freight_supply_news")
    for t in range(min_train, len(data)):
        train = data.iloc[:t].dropna()
        if len(train) < min_train or not np.isfinite(data.iloc[t]).all():
            continue
        X = np.c_[np.ones(len(train)), train.iloc[:, 1:].to_numpy()]
        beta = np.linalg.lstsq(X, train.iloc[:, 0].to_numpy(), rcond=None)[0]
        result.iloc[t] = data.iloc[t, 0] - np.r_[1., data.iloc[t, 1:].to_numpy()] @ beta
    return result


@dataclass
class RealtimePanel:
    region: str
    as_of: str
    news: pd.DataFrame
    quarterly_factors: pd.DataFrame
    factor_uncertainty: pd.DataFrame
    persistence: pd.DataFrame
    controls: pd.DataFrame
    policy_benchmarks: pd.DataFrame
    survey_distributions: pd.DataFrame
    price_quantity: pd.DataFrame
    availability: pd.DataFrame
    catalog: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    @property
    def bridge_effects(self):
        return self.quarterly_factors

    @property
    def mapping(self):
        return {"demand_factor": {"shock": "demand"},
                "supply_factor": {"shock": "supply"}}

    def policy_path(self, horizon: int) -> tuple[np.ndarray, str]:
        if "market" in self.policy_benchmarks:
            values = self.policy_benchmarks["market"]
            if set(range(1, horizon + 1)) <= set(values.index):
                return values.reindex(range(1, horizon + 1)).to_numpy(float), "OIS/futures adapter"
        fallback = self.metadata.get("fallback_market_path", [])
        values = np.asarray(fallback[:horizon], dtype=float)
        if len(values) == horizon:
            return values, "government-yield fallback (contains term/risk premia)"
        return np.full(horizon, np.nan), "unavailable"

    def save(self, folder: str | Path):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        for name, value in (("release_news_monthly", self.news),
                            ("factor_indices_quarterly", self.quarterly_factors),
                            ("factor_uncertainty_quarterly", self.factor_uncertainty),
                            ("inflation_persistence_monthly", self.persistence),
                            ("controls_monthly", self.controls),
                            ("policy_benchmarks", self.policy_benchmarks),
                            ("survey_distributions", self.survey_distributions),
                            ("price_quantity_classification", self.price_quantity),
                            ("availability", self.availability),
                            ("indicator_catalog", self.catalog)):
            value.to_csv(folder / f"{name}.csv", index_label=value.index.name or "period")
        (folder / "realtime_panel.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")


def _snapshot_from_root(root: Path) -> Path:
    return root / "data" / "raw" / (root / "data" / "LATEST").read_text().strip()


def build_realtime_panel(region: str, as_of: str, vintage_mode: str = "strict",
                         premium_adapter: Callable | Mapping | None = None, *,
                         root: str | Path | None = None,
                         snapshot_path: str | Path | None = None,
                         config: Mapping | None = None) -> RealtimePanel:
    """Build V4 signals using only observations available at ``as_of``."""
    if region not in ("EA", "US"):
        raise ValueError("region must be EA or US")
    root_path = Path(root or Path(__file__).resolve().parents[1])
    snap = Path(snapshot_path) if snapshot_path else _snapshot_from_root(root_path)
    cfg = dict(config or json.loads((root_path / "config.json").read_text()))
    old = build_factor_panel(snap, region, as_of, cfg)
    catalog = indicator_catalog(region)
    by_name = {s.name: s for s in DEFAULT_REGISTRY}
    block_columns = {"demand": [], "supply": []}
    transformed = old.transformed.copy()
    # Explicit fix for the V3 role-loss bug.
    if region == "US" and "us_labor_tightness" in transformed:
        block_columns["demand"].append("us_labor_tightness")
    for column in transformed:
        role = by_name[column].role if column in by_name else None
        if column == "oil_demand" or role == "demand":
            block_columns["demand"].append(column)
        if column == "oil_supply" or role == "supply":
            block_columns["supply"].append(column)
    news_parts, monthly_factors, uncertainty, block_meta = {}, {}, {}, {}
    v4cfg = cfg.get("v4", {})
    for block, columns in block_columns.items():
        columns = list(dict.fromkeys(columns))
        raw_news, robust_news, diagnostics = release_news(
            transformed[columns], lags=int(v4cfg.get("news_ar_lags", 2)),
            min_train=int(v4cfg.get("news_min_train", 24)), nu=7.)
        for column in columns:
            news_parts[column] = robust_news[column]
        weights = {}
        if block == "demand":
            preferred = "us_ebp" if region == "US" else "ea_ciss"
            if preferred in columns:
                weights[preferred] = float(v4cfg.get("credit_series_weight", 2.0))
        factor, stats = fit_dynamic_factor(
            robust_news, min_obs=int(v4cfg.get("min_factor_observations", 24)),
            clip=float(v4cfg.get("factor_clip", 5.0)), series_weights=weights)
        monthly_factors[f"{block}_factor"] = factor
        uncertainty[f"{block}_factor_variance"] = pd.Series(
            stats["factor_variance_path"], index=factor.index)
        block_meta[block] = {**stats, "news": diagnostics,
                             "raw_news_nonmissing": raw_news.notna().sum().to_dict()}
    news_frame = pd.DataFrame(news_parts, index=transformed.index)
    monthly = pd.DataFrame(monthly_factors, index=transformed.index)
    quarterly = monthly.groupby(monthly.index.asfreq("Q")).mean()
    q_uncertainty = pd.DataFrame(uncertainty, index=monthly.index).groupby(
        monthly.index.asfreq("Q")).mean()
    # Existing controls are retained outside the two shock equations.
    persistence_tokens = ("wage", "inflation", "trimmed", "median", "cie", "pcci", "momentum", "eci")
    persistence_names = [c for c in old.controls if any(token in c for token in persistence_tokens)]
    persistence = old.controls[persistence_names].copy()
    controls = old.controls.drop(columns=persistence_names, errors="ignore")
    policy = old.policy.copy()
    surveys = pd.DataFrame(index=policy.index)
    if premium_adapter is not None:
        injected = premium_adapter(region, as_of) if callable(premium_adapter) else premium_adapter
        if not isinstance(injected, Mapping):
            raise ValueError("premium_adapter must return a mapping")
        policy = pd.DataFrame(injected.get("policy", policy))
        surveys = pd.DataFrame(injected.get("survey", surveys))
    manifest = json.loads((snap / "manifest.json").read_text())
    archived_mode = manifest.get("factor_data", {}).get("vintage_mode", "unknown")
    strict_eligible = archived_mode in ("provider-vintages", "strict-real-time")
    available_columns = ({c for c in news_frame if news_frame[c].notna().any()} |
                         {c for c in persistence if persistence[c].notna().any()} |
                         {c for c in controls if controls[c].notna().any()} |
                         {c for c in policy if policy[c].notna().any()})
    status = catalog.assign(available=catalog.name.isin(available_columns))
    # A transparent price-quantity anchor runs even when the stricter oil VAR
    # rejects all rotations. Ambiguous dates cannot enter either factor.
    price_quantity = pd.DataFrame()
    try:
        brent = _monthly_raw(snap, by_name["brent"], as_of).reindex(transformed.index)
        production = _monthly_raw(snap, by_name["oil_production"], as_of).reindex(transformed.index)
        pq_input = pd.DataFrame({
            "price": transform_series(brent, "log_diff_1"),
            "quantity": transform_series(production, "log_diff_1")})
        pq_news, _, _ = release_news(pq_input, lags=2,
                                      min_train=int(v4cfg.get("news_min_train", 24)), nu=7.)
        price_quantity = classify_price_quantity(pq_news.price, pq_news.quantity)
    except (KeyError, ValueError):
        pass
    metadata = {
        "model_version": "v4-candidate", "region": region, "as_of": str(as_of),
        "requested_vintage_mode": vintage_mode, "archived_vintage_mode": archived_mode,
        "strict_vintage_eligible": strict_eligible,
        "strict_vintage_reason": (None if strict_eligible else
            "release dates are archived, but most historical values are current revised observations"),
        "blocks": block_meta, "indicator_counts": status.groupby(
            ["production_status", "available"]).size().rename("count").reset_index().to_dict("records"),
        "policy_adapter_supplied": premium_adapter is not None,
        "policy_primary_available": premium_adapter is not None,
        "fallback_policy_data": list(policy.columns) if premium_adapter is None else [],
        "fallback_market_path": old.market_path(int(cfg.get("horizon", 8))).tolist(),
        "student_t_nu": 7, "factor_cross_loadings": False,
        "oil_identification": old.metadata.get("oil_identification", {}),
        "oil_warning": old.metadata.get("oil_warning"),
    }
    return RealtimePanel(region, str(as_of), news_frame, quarterly, q_uncertainty,
                         persistence, controls, policy, surveys, price_quantity,
                         old.availability, status, metadata)


def quarter_end_observations(snapshot_path: str | Path, region: str, as_of: str,
                             config: Mapping, inflation: str = "cpi", *,
                             origin=None) -> pd.DataFrame:
    """Primary V4 target: last available policy observation in each quarter."""
    snapshot_path = Path(snapshot_path)
    base = base_panel(snapshot_path, region, as_of, inflation)
    if region == "EA":
        changes = read_series(snapshot_path, "ea_rate")
        daily = changes.reindex(pd.date_range(changes.index.min(), pd.Timestamp(as_of), freq="D")).ffill()
        rate = daily.groupby(daily.index.to_period("Q")).last()
    else:
        monthly = read_series(snapshot_path, "us_rate")
        rate = monthly.groupby(monthly.index.asfreq("Q")).last()
    base["rate"] = rate.reindex(base.index)
    if origin is not None:
        return realtime_observations(base, region, config, origin)
    base["gap"] = causal_gap(base.gdp, config["trend"])
    result = base.loc[config["start"]:, ["rate", "inflation", "gap"]]
    complete = result.dropna()
    return result.loc[complete.index[0]:complete.index[-1]]


def _joint_objective(obs, region, target, factors, bridge_prior_sd):
    def objective(theta):
        p = decode(theta[:len(NAMES)])
        lambdas = np.asarray(theta[len(NAMES):])
        mapping = {
            "demand_factor": {"shock": "demand", "coefficient": lambdas[0]},
            "supply_factor": {"shock": "supply", "coefficient": lambdas[1]},
        }
        try:
            model = NKModel(obs, target, factors=factors, factor_mapping=mapping)
            value = -model.loglike(p, transformed=True) + penalty(p, region)
            value += .5 * float(np.sum((lambdas / bridge_prior_sd) ** 2))
            return float(value) if np.isfinite(value) else 1e12
        except (ValueError, np.linalg.LinAlgError):
            return 1e12
    return objective


def fit_structural_v4(observations: pd.DataFrame, panel: RealtimePanel,
                      policy_target: str = "quarter_end",
                      shocks=("demand", "supply"), config: Mapping | None = None,
                      warm: Mapping | None = None):
    """Jointly estimate NK parameters and both nonnegative bridge loadings."""
    if tuple(shocks) != ("demand", "supply"):
        raise ValueError("V4 permits exactly demand and supply shocks")
    if policy_target not in ("quarter_end", "quarter_average"):
        raise ValueError("Unknown policy target")
    cfg = dict(config or json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text()))
    factors = panel.quarterly_factors.reindex(observations.index)
    if not np.isfinite(factors.to_numpy()).all():
        raise ValueError("Quarterly V4 factors do not cover all structural observations")
    warm_params = warm.get("params") if isinstance(warm, Mapping) else None
    baseline = fit(observations, panel.region, cfg, warm=warm_params,
                   starts=int(cfg.get("v4", {}).get("joint_starts", 3)),
                   maxiter=int(cfg.get("v4", {}).get("joint_maxiter", 600)))
    prior_sd = float(cfg.get("v4", {}).get("bridge_prior_sd", .35))
    fun = _joint_objective(observations, panel.region, cfg["inflation_target"], factors, prior_sd)
    rng = np.random.default_rng(cfg["seed"] + (0 if panel.region == "EA" else 31))
    warm_lambdas = None
    if isinstance(warm, Mapping) and warm.get("factor_mapping"):
        warm_lambdas = [warm["factor_mapping"][f"{block}_factor"]["coefficient"]
                        for block in ("demand", "supply")]
    starts = [np.r_[encode(baseline["params"]), warm_lambdas or [.08, .08]]]
    for _ in range(int(cfg.get("v4", {}).get("joint_starts", 3)) - 1):
        starts.append(np.r_[np.clip(encode(baseline["params"]) + rng.normal(0, .05, len(NAMES)), .001, .999),
                            rng.uniform(.01, .20, 2)])
    bounds = [(0., 1.)] * len(NAMES) + [(0., 1.5), (0., 1.5)]
    attempts = [minimize(fun, start, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": int(cfg.get("v4", {}).get("joint_maxiter", 600)),
                                  "ftol": 1e-10, "gtol": 1e-4,
                                  "eps": 1e-5, "maxls": 50,
                                  "maxfun": 50000}) for start in starts]
    best = min(attempts, key=lambda value: value.fun)
    if not best.success:
        retry = minimize(fun, best.x, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": int(cfg.get("v4", {}).get(
                             "joint_retry_maxiter", 3*cfg.get("v4", {}).get("joint_maxiter", 600))),
                                  "ftol": 1e-9, "gtol": 2e-4,
                                  "eps": 1e-5, "maxls": 60,
                                  "maxfun": 75000})
        attempts.append(retry)
        if retry.fun <= best.fun + 1e-7:
            best = retry
    p = decode(best.x[:len(NAMES)]); lambdas = best.x[len(NAMES):]
    mapping = {
        "demand_factor": {"shock": "demand", "coefficient": float(lambdas[0])},
        "supply_factor": {"shock": "supply", "coefficient": float(lambdas[1])},
    }
    model = NKModel(observations, cfg["inflation_target"], factors=factors,
                    factor_mapping=mapping)
    filtered = model.filter(p, cov_type="none")
    boundary = [NAMES[i] for i, value in enumerate(best.x[:len(NAMES)]) if min(value, 1-value) < .005]
    result = {
        "model_version": "v4-candidate-joint-bridge", "region": panel.region,
        "policy_target": policy_target, "params": p.tolist(), "names": NAMES,
        "sigma": 1., "objective": float(best.fun), "loglike": float(filtered.llf),
        "converged": bool(best.success), "factor_mapping": mapping,
        "factor_stats": model.factor_stats, "bridge_prior_sd": prior_sd,
        "baseline_v2_objective": baseline["objective"],
        "joint_estimation": True, "posterior_summary": "regularized joint mode",
        "factor_uncertainty_propagated": False,
        "architecture": {"two_persistent_macro_shocks": True,
                         "delayed_supply_passthrough_state": False,
                         "slow_rstar_state": False,
                         "censored_elb_measurement": False,
                         "hierarchical_cross_region_posterior": False},
        "parameters_near_bounds": boundary,
        "warnings": ([] if best.success else ["Joint optimizer did not converge"]) +
                    (["Full posterior and factor uncertainty required before release"]),
        "attempts": [{"objective": float(a.fun), "success": bool(a.success),
                      "iterations": int(a.nit), "message": str(a.message)} for a in attempts],
    }
    return result


def _direct_features(observations, structural, panel):
    p = np.asarray(structural["params"])
    factors = panel.quarterly_factors.reindex(observations.index)
    model = NKModel(observations, factors=factors,
                    factor_mapping=structural["factor_mapping"],
                    factor_stats=structural.get("factor_stats"))
    states = model.filter(p, cov_type="none").filtered_state.T
    frame = pd.DataFrame(index=observations.index)
    frame["rate"] = observations.rate
    frame["rate_change"] = observations.rate.diff()
    frame["gap"] = observations.gap
    frame["demand_state"] = states[:, 0]
    frame["supply_state"] = states[:, 1]
    frame["demand_innovation"] = frame.demand_state - p[3] * frame.demand_state.shift()
    frame["supply_innovation"] = frame.supply_state - p[4] * frame.supply_state.shift()
    for name in factors:
        frame[name] = factors[name]
    # Underlying inflation, expectations, r* and the channel-specific credit
    # series are forecast predictors, never additional structural shocks.
    auxiliary = pd.concat([panel.persistence, panel.controls], axis=1)
    auxiliary_q = auxiliary.groupby(auxiliary.index.asfreq("Q")).mean()
    for name in auxiliary_q:
        # These are observed slow controls (expectations, wages, r*), so their
        # last released level remains the current information set. Shock news
        # below is never filled.
        values = auxiliary_q[name].reindex(frame.index).ffill(limit=4)
        if values.notna().sum() >= 24:
            frame[name] = values
    news_q = panel.news.groupby(panel.news.index.asfreq("Q")).mean()
    for name in ("us_labor_tightness", "us_ebp", "ea_ciss"):
        if name in news_q and news_q[name].notna().sum() >= 24:
            frame[name + "_news"] = news_q[name].reindex(frame.index)
    return frame


def bayesian_ridge_direct(features: pd.DataFrame, target: pd.Series, horizon: int,
                          prior_precision: float = 10.) -> dict:
    y = target.shift(-horizon)
    data = features.join(y.rename("target")).dropna()
    if len(data) < max(24, features.shape[1] + 5):
        return {"mean": np.nan, "sd": np.nan, "n": len(data), "coefficients": {}}
    X = data[features.columns].to_numpy(float); values = data.target.to_numpy(float)
    mean, scale = X.mean(0), X.std(0); scale[scale < 1e-10] = 1.
    Z = (X - mean) / scale
    design = np.c_[np.ones(len(Z)), Z]
    prior = np.eye(design.shape[1]) * prior_precision; prior[0, 0] = 1e-8
    precision = design.T @ design + prior
    beta = np.linalg.solve(precision, design.T @ values)
    residual = values - design @ beta
    variance = float(residual @ residual / max(1, len(values) - design.shape[1]))
    covariance = variance * np.linalg.inv(precision)
    # Unreleased current measurements remain missing in the structural filter.
    # The direct regression uses the last observed predictor, without backfill.
    latest_values = features.ffill().iloc[-1].to_numpy(float)
    if not np.isfinite(latest_values).all():
        return {"mean": np.nan, "sd": np.nan, "n": len(data), "coefficients": {}}
    latest = np.r_[1., (latest_values - mean) / scale]
    prediction = float(latest @ beta)
    sd = float(np.sqrt(max(0., variance + latest @ covariance @ latest)))
    return {"mean": prediction, "sd": sd, "n": len(data),
            "coefficients": dict(zip(["intercept", *features.columns], beta)),
            "prior_precision": prior_precision}


def forecast_v4(observations: pd.DataFrame, structural: Mapping,
                panel: RealtimePanel, config: Mapping | None = None,
                horizons=(1, 2, 4, 8), secondary_target="quarter_average",
                ensemble_weights: Mapping | None = None) -> pd.DataFrame:
    """Standalone structural/direct/market/survey paths and locked ensembles."""
    cfg = dict(config or json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text()))
    max_h = max(horizons); factors = panel.quarterly_factors.reindex(observations.index)
    future_index = pd.period_range(observations.index[-1] + 1, periods=max_h, freq="Q")
    # With no explicit scenario, future release surprises have conditional mean
    # zero. In raw factor units this equals each training mean stored by NKModel.
    future_factors = pd.DataFrame({
        name: structural["factor_stats"][name]["mean"]
        for name in structural["factor_mapping"]}, index=future_index)
    structural_path = mean_path(observations, structural["params"], cfg, max_h,
                                factors=factors,
                                factor_mapping=structural["factor_mapping"],
                                factor_stats=structural.get("factor_stats"),
                                future_factor_paths=future_factors)[:, 0]
    features = _direct_features(observations, structural, panel)
    weights = ensemble_weights or {}
    rows = []
    for horizon in horizons:
        direct = bayesian_ridge_direct(features, observations.rate, horizon,
                                       float(cfg.get("v4", {}).get("direct_prior_precision", 10.)))
        market_path, market_source = panel.policy_path(max_h)
        market = survey = np.nan
        if np.isfinite(market_path[horizon-1]):
            market = float(market_path[horizon-1])
        if horizon in panel.survey_distributions.index:
            survey = float(panel.survey_distributions.loc[horizon].get("median", np.nan))
        components = {"structural": structural_path[horizon-1],
                      "direct": direct["mean"], "survey": survey, "market": market}
        w = weights.get(horizon, weights.get(str(horizon), {}))
        valid_weight = bool(w) and set(w) <= set(components) and abs(sum(w.values()) - 1.) < 1e-8 and min(w.values()) >= 0
        ensemble = sum(w[name] * components[name] for name in w) if valid_weight and all(np.isfinite(components[name]) for name in w) else np.nan
        rows.append({"horizon": horizon, "quarter": str(observations.index[-1] + horizon),
                     **components, "direct_sd": direct["sd"], "direct_n": direct["n"],
                     "market_source": market_source,
                     "ensemble": ensemble,
                     "ensemble_weight_source": "prior historical origins" if valid_weight else "unavailable"})
    return pd.DataFrame(rows)


def scenario_forecasts_v4(observations: pd.DataFrame, structural: Mapping,
                          panel: RealtimePanel, config: Mapping,
                          horizon: int | None = None) -> pd.DataFrame:
    """Deterministic one-SD Demand/Supply scenarios around zero future news."""
    horizon = int(horizon or config.get("horizon", 8))
    factors = panel.quarterly_factors.reindex(observations.index)
    future_index = pd.period_range(observations.index[-1]+1, periods=horizon, freq="Q")
    future = pd.DataFrame({name: structural["factor_stats"][name]["mean"]
                           for name in structural["factor_mapping"]}, index=future_index)
    definitions = {
        "baseline": {}, "demand_plus_1sd": {"demand": 1},
        "demand_minus_1sd": {"demand": -1},
        "supply_plus_1sd": {"supply": 1},
        "supply_minus_1sd": {"supply": -1},
        "demand_plus_supply_plus": {"demand": 1, "supply": 1},
        "demand_plus_supply_minus": {"demand": 1, "supply": -1},
        "demand_minus_supply_plus": {"demand": -1, "supply": 1},
        "demand_minus_supply_minus": {"demand": -1, "supply": -1},
    }
    paths = {name: mean_path(
        observations, structural["params"], config, horizon=horizon,
        shocks=shocks, factors=factors, factor_mapping=structural["factor_mapping"],
        factor_stats=structural["factor_stats"], future_factor_paths=future)
        for name, shocks in definitions.items()}
    rows = []
    for h in range(horizon):
        for j, variable in enumerate(observations.columns):
            row = {"quarter": str(observations.index[-1]+h+1),
                   "horizon": h+1, "variable": variable}
            row.update({name: path[h, j] for name, path in paths.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_release_gates(metrics: pd.DataFrame | None, fit_results: list[Mapping],
                           panels: list[RealtimePanel], block_tests: pd.DataFrame | None = None,
                           density_metrics: pd.DataFrame | None = None) -> dict:
    reasons = []
    expected_regions = {"EA", "US"}
    if {p.region for p in panels} != expected_regions or {r.get("region") for r in fit_results} != expected_regions:
        reasons.append("EA/US panels or structural fits are incomplete")
    if not all(p.metadata.get("strict_vintage_eligible", False) for p in panels):
        reasons.append("strict provider-vintage histories are incomplete")
    if not all(r.get("joint_estimation", False) for r in fit_results):
        reasons.append("factor bridges were not jointly estimated")
    if not all(r.get("posterior_summary") == "posterior median" and r.get("factor_uncertainty_propagated") for r in fit_results):
        reasons.append("posterior medians with factor uncertainty are incomplete")
    if not all(r.get("architecture", {}).get("delayed_supply_passthrough_state", False) for r in fit_results):
        reasons.append("the delayed supply pass-through state is incomplete")
    if not all(r.get("architecture", {}).get("slow_rstar_state", False) for r in fit_results):
        reasons.append("the slow r-star state is incomplete")
    if not all(r.get("architecture", {}).get("censored_elb_measurement", False) for r in fit_results):
        reasons.append("the censored effective-lower-bound measurement is incomplete")
    if not all(r.get("architecture", {}).get("hierarchical_cross_region_posterior", False) for r in fit_results):
        reasons.append("hierarchical cross-region estimation is incomplete")
    if not all(p.metadata.get("policy_primary_available", False) for p in panels):
        reasons.append("OIS/futures and policy-survey adapters are incomplete")
    if not all(not p.price_quantity.empty for p in panels):
        reasons.append("price-quantity anchors are incomplete")
    if not all(not p.metadata.get("oil_warning") for p in panels):
        reasons.append("three-month oil sign restrictions fail with the available quantity proxy")
    if not all(r.get("converged", False) and not r.get("parameters_near_bounds") for r in fit_results):
        reasons.append("optimizer convergence or parameter-bound criterion failed")
    if block_tests is None or block_tests.empty:
        reasons.append("nested block stability tests are missing")
    elif not {"region", "block", "sign_stability", "improvement_pct"} <= set(block_tests):
        reasons.append("block stability schema is incomplete")
    else:
        valid_blocks = (np.isfinite(block_tests[["sign_stability", "improvement_pct"]].to_numpy(float)).all()
                        and set(block_tests.region) == expected_regions)
        accepted = (block_tests.sign_stability.between(.80, 1.)) & (block_tests.improvement_pct >= 1.)
        if not valid_blocks or not accepted.all():
            reasons.append("one or more indicator blocks fail stability/improvement gates")
    if metrics is None or metrics.empty:
        reasons.append("strict nested forecast metrics are missing")
    elif not {"region", "horizon", "model", "rmse"} <= set(metrics):
        reasons.append("forecast metrics schema is incomplete")
    else:
        primary = metrics[metrics.horizon.isin([1, 2, 4])]
        if "phase" in primary:
            primary = primary[primary.phase == "all"]
        for region in sorted(expected_regions):
            group = primary[primary.region == region]
            valid = (not group.empty and not group.duplicated(["horizon", "model"]).any()
                     and np.isfinite(group.rmse.to_numpy(float)).all() and (group.rmse >= 0).all())
            if valid:
                ensemble = group[group.model == "ensemble"].set_index("horizon").rmse
                standalone = group[group.model != "ensemble"].groupby("horizon").rmse.min()
                aligned = pd.concat([ensemble, standalone], axis=1).reindex([1, 2, 4])
                valid = (np.isfinite(aligned.to_numpy()).all()
                         and (aligned.iloc[:, 0] <= .97 * aligned.iloc[:, 1]).all())
            if not valid:
                reasons.append(f"{region} ensemble lacks complete finite metrics or does not beat every best standalone primary horizon by 3%")
    density_columns = ["crps", "log_score", "covered_50", "covered_80", "covered_95"]
    if density_metrics is None or density_metrics.empty:
        reasons.append("CRPS, log score and interval coverage are missing")
    elif not {"region", "horizon", *density_columns} <= set(density_metrics):
        reasons.append("density metrics schema is incomplete")
    else:
        finite = np.isfinite(density_metrics[density_columns].to_numpy(float)).all()
        binary = density_metrics[["covered_50", "covered_80", "covered_95"]].isin([0, 1]).all().all()
        if not finite or not binary or (density_metrics.crps < 0).any():
            reasons.append("density metrics contain invalid or nonfinite values")
        for region in sorted(expected_regions):
            for horizon in (1, 2, 4):
                group = density_metrics[(density_metrics.region == region) & (density_metrics.horizon == horizon)]
                if len(group) < 8:
                    reasons.append(f"{region} horizon {horizon} density evidence is incomplete")
                    continue
                coverage = group[["covered_50", "covered_80", "covered_95"]].mean().to_numpy(float)
                if not np.isfinite(coverage).all() or (np.abs(coverage - [.50, .80, .95]) > [.15, .15, .10]).any():
                    reasons.append(f"{region} horizon {horizon} empirical density coverage is materially miscalibrated")
    return {"status": "release" if not reasons else "candidate",
            "passed": not reasons, "reasons": reasons}


def _simplex_weights(history: pd.DataFrame, models: list[str]) -> dict:
    if history.empty or not models:
        return {}
    wide = history.pivot_table(index=["origin", "target", "horizon"],
                               columns="model", values=["actual", "prediction"])
    if len(wide) < 8 or any(("prediction", name) not in wide for name in models):
        return {}
    actual = wide[("actual", models[0])].to_numpy(float)
    predictions = np.column_stack([wide[("prediction", name)].to_numpy(float)
                                   for name in models])
    valid = np.isfinite(actual) & np.isfinite(predictions).all(axis=1)
    if valid.sum() < 8:
        return {}
    objective = lambda weights: float(np.mean((predictions[valid] @ weights - actual[valid]) ** 2))
    fit_result = minimize(objective, np.full(len(models), 1/len(models)),
                          method="SLSQP", bounds=[(0., 1.)] * len(models),
                          constraints={"type": "eq", "fun": lambda w: w.sum() - 1.})
    if not fit_result.success:
        return {}
    return dict(zip(models, fit_result.x.astype(float)))


def ensemble_weights_v4(predictions: pd.DataFrame,
                        horizons=(1, 2, 4, 8), as_of=None) -> dict:
    """Fit current forecast weights from completed historical origins only."""
    result = {}
    if as_of is not None:
        predictions = completed_prediction_history(predictions, as_of)
    if predictions.empty:
        return result
    for horizon in horizons:
        history = predictions[(predictions.horizon == horizon) &
                              (predictions.model != "ensemble")]
        counts = history.groupby("model").size()
        models = [name for name in ("structural", "direct", "survey", "market")
                  if counts.get(name, 0) >= 8]
        weights = _simplex_weights(history, models) if len(models) >= 2 else {}
        if weights:
            result[int(horizon)] = weights
    return result


def block_stability_diagnostics(panel: RealtimePanel,
                                min_months: int = 120, step: int = 12) -> pd.DataFrame:
    """Pre-specified expanding-window loading stability by economic block.

    Forecast improvement is deliberately left missing until the corresponding
    nested leave-one-block-out backtest is run; this makes the release gate fail
    closed rather than substituting an in-sample fit statistic.
    """
    if panel.region == "US":
        groups = {
            "real_demand": ["us_real_consumption", "us_retail", "us_industrial_production"],
            "labour": ["us_payrolls", "us_initial_claims", "us_labor_tightness"],
            "credit": ["us_loan_demand", "us_credit_standards", "us_anfci", "us_ebp"],
            "transport": ["gscpi", "oil_supply"], "food": ["food_prices"]}
    else:
        groups = {
            "real_demand": ["ea_retail", "ea_industrial_production", "ea_unemployment"],
            "credit": ["ea_loan_demand", "ea_credit_standards", "ea_ciss"],
            "transport": ["gscpi", "oil_supply"],
            "energy_input_costs": ["ea_gas", "ea_ppi_energy", "ea_ppi_intermediate"],
            "food": ["food_prices"]}
    rows = []
    for group, requested in groups.items():
        columns = [name for name in requested if name in panel.news and panel.news[name].notna().sum() >= 24]
        signs = []
        for end in range(min_months, len(panel.news)+1, step):
            frame = panel.news[columns].iloc[:end]
            if not columns or all(frame[c].notna().sum() < 24 for c in columns):
                continue
            try:
                _, stats = fit_dynamic_factor(frame, min_obs=24)
            except ValueError:
                continue
            signs.extend(np.sign(value) for value in stats["loadings"].values() if value != 0)
        if signs:
            positive = np.mean(np.asarray(signs) > 0)
            stability = float(max(positive, 1-positive))
        else:
            stability = np.nan
        rows.append({"region": panel.region, "block": group,
                     "available_series": len(columns), "sign_stability": stability,
                     "improvement_pct": np.nan,
                     "production_eligible": False,
                     "reason": "nested leave-one-block-out RMSE not yet computed"})
    return pd.DataFrame(rows)


def _normal_scores(actual, mean, sd):
    sd = max(float(sd), 1e-6); z = (actual - mean) / sd
    phi = np.exp(-.5*z*z) / np.sqrt(2*np.pi)
    Phi = .5 * (1 + erf(z/np.sqrt(2)))
    crps = sd * (z*(2*Phi-1) + 2*phi - 1/np.sqrt(np.pi))
    log_score = .5*np.log(2*np.pi*sd*sd) + .5*z*z
    return float(crps), float(log_score)


def backtest_v4(snapshot_path: str | Path, region: str, config: Mapping,
                premium_adapter=None, start: str | None = None,
                max_origins: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Expanding, release-date-aware V4 backtest with nested ensemble weights.

    When the snapshot has current revised history the output remains
    pseudo-real-time and cannot pass the strict-vintage gate.
    """
    truth = quarter_end_observations(snapshot_path, region, config["as_of"], config)
    start_period = pd.Period(start or config["backtest_start"], freq="Q")
    origins = truth.index[(truth.index >= start_period) & (truth.index < truth.index[-1])]
    if max_origins is not None:
        origins = origins[-int(max_origins):]
    rows, density_rows = [], []
    horizons = tuple(config.get("evaluation_horizons", (1,2,4,8)))
    fast = json.loads(json.dumps(dict(config)))
    fast.setdefault("v4", {})
    fast["v4"]["joint_starts"] = int(fast["v4"].get("backtest_starts", 1))
    fast["v4"]["joint_maxiter"] = int(fast["v4"].get("backtest_maxiter", 250))
    fast["starts"] = fast["v4"]["joint_starts"]
    fast["maxiter"] = fast["v4"]["joint_maxiter"]
    warm = None
    for number, origin in enumerate(origins, 1):
        cutoff = origin.end_time.normalize()
        panel = build_realtime_panel(region, str(cutoff.date()), "strict",
                                     premium_adapter, snapshot_path=snapshot_path,
                                     config=fast)
        train = quarter_end_observations(snapshot_path, region, config["as_of"],
                                         config, origin=origin)
        structural = fit_structural_v4(train, panel, "quarter_end", config=fast,
                                       warm=warm)
        if structural["converged"]:
            warm = structural
        standalone = forecast_v4(train, structural, panel, fast, horizons=horizons)
        for record in standalone.to_dict("records"):
            h = int(record["horizon"]); target = origin + h
            if target not in truth.index or not np.isfinite(truth.loc[target, "rate"]):
                continue
            actual = float(truth.loc[target, "rate"])
            available_models = []
            for model_name in ("structural", "direct", "survey", "market"):
                prediction = record[model_name]
                if model_name in ("structural", "direct") and not structural["converged"]:
                    continue
                if np.isfinite(prediction):
                    rows.append({"region": region, "origin": str(origin),
                                 "target": str(target), "horizon": h,
                                 "model": model_name, "actual": actual,
                                 "prediction": prediction,
                                 "error": prediction-actual,
                                 "structural_fit_converged": structural["converged"]})
                    available_models.append(model_name)
            prior = pd.DataFrame(rows)
            prior = completed_prediction_history(prior[prior.horizon == h], origin)
            weights = _simplex_weights(prior, available_models)
            if weights:
                ensemble = sum(weights[name] * record[name] for name in weights)
                rows.append({"region": region, "origin": str(origin),
                             "target": str(target), "horizon": h, "model": "ensemble",
                             "actual": actual, "prediction": ensemble,
                             "error": ensemble-actual,
                             "structural_fit_converged": structural["converged"]})
            if structural["converged"] and np.isfinite(record["direct"]) and np.isfinite(record["direct_sd"]):
                crps, log_score = _normal_scores(actual, record["direct"], record["direct_sd"])
                density_rows.append({"region": region, "origin": str(origin),
                                     "target": str(target), "horizon": h,
                                     "model": "direct", "crps": crps,
                                     "log_score": log_score,
                                     "covered_50": abs(actual-record["direct"]) <= .67449*record["direct_sd"],
                                     "covered_80": abs(actual-record["direct"]) <= 1.28155*record["direct_sd"],
                                     "covered_95": abs(actual-record["direct"]) <= 1.95996*record["direct_sd"]})
        print(f"V4 backtest {region} {number}/{len(origins)}: {origin}, "
              f"converged={structural['converged']}", flush=True)
    predictions = pd.DataFrame(rows)
    metrics = []
    if not predictions.empty:
        targets = pd.PeriodIndex(predictions.target, freq="Q")
        phases = {"all": np.ones(len(predictions), dtype=bool),
                  "post_2021": targets >= pd.Period("2021Q1")}
        for phase, mask in phases.items():
            for (model_name, horizon), group in predictions[mask].groupby(["model", "horizon"]):
                metrics.append({"region": region, "phase": phase,
                                "model": model_name, "horizon": horizon,
                                "n": len(group), "mae": float(group.error.abs().mean()),
                                "rmse": float(np.sqrt(np.mean(group.error**2)))})
    return predictions, pd.DataFrame(metrics), pd.DataFrame(density_rows)


def write_candidate_summary(root: str | Path, panels: list[RealtimePanel],
                            fits: list[Mapping] | None = None, gates: Mapping | None = None):
    root = Path(root); out = root / "outputs" / "v4_candidate"; out.mkdir(parents=True, exist_ok=True)
    lines = ["# Zinsmodell V4 – Kandidatenstatus", "",
             "V4 nutzt Release-Innovationen, zwei theoriegebundene Faktoren und eine gemeinsame Schätzung der Faktorbrücken mit dem NK-Kern. Der Bericht trennt implementierte Funktionen von offenen Freigabekriterien.", "",
             "## Implementierter Kern", "",
             "- Primärziel: Leitzins am Quartalsende; Quartalsdurchschnitt bleibt als V3-Vergleich erhalten.",
             "- Expanding AR(2) plus verzögertes Blocksignal erzeugt News ohne aktuelle oder zukünftige Releases.",
             "- Student-t-Robustifizierung mit sieben Freiheitsgraden; ungekappte News bleiben rekonstruierbar.",
             "- EBP/CISS erhalten doppeltes vorab festgelegtes Gewicht; VIX bleibt außerhalb der Schockfaktoren.",
             "- Demand- und Supply-Brücken werden zusammen mit den NK-Parametern geschätzt.",
             "- Direkte Bayesian-Ridge-Prognosen werden separat für 1, 2, 4 und 8 Quartale erzeugt.",
             "- Ensemblegewichte sind nichtnegativ, summieren sich auf eins und stammen ausschließlich aus abgeschlossenen früheren Backtestursprüngen.", ""]
    fit_by_region = {result["region"]: result for result in (fits or [])}
    for panel in panels:
        panel.save(out / panel.region)
        available = int(panel.catalog.available.sum())
        lines += [f"## {panel.region}", "", f"Verfügbare bzw. konstruierte Reihen: **{available}/{len(panel.catalog)}**.",
                  f"Strikter Vintage-Status: **{'erfüllt' if panel.metadata['strict_vintage_eligible'] else 'nicht erfüllt'}**.", ""]
        result = fit_by_region.get(panel.region)
        if result:
            mapping = result["factor_mapping"]
            lines += [f"Gemeinsam geschätzte Brücke: `lambda_D={mapping['demand_factor']['coefficient']:.4f}`, "
                      f"`lambda_S={mapping['supply_factor']['coefficient']:.4f}`. Optimizer: **{'konvergiert' if result['converged'] else 'nicht konvergiert'}**.", ""]
        for block in ("demand", "supply"):
            meta = panel.metadata["blocks"][block]
            ordered = sorted(meta["loadings"].items(), key=lambda item: abs(item[1]), reverse=True)[:5]
            lines += [f"Stärkste {block.title()}-Ladungen: " + ", ".join(
                f"`{name}` {value:.2f}" for name, value in ordered) + ".", ""]
        if panel.metadata.get("oil_warning"):
            lines += ["Ölmodul: **nicht in den Faktoren**. " + panel.metadata["oil_warning"] +
                      " Die auf drei Monate verschärfte Vorzeichenrestriktion wird nicht auf eine Impact-only-Lösung zurückgesetzt.", ""]
        forecast_path = out / panel.region / "forecast_standalone.csv"
        if forecast_path.exists():
            forecast = pd.read_csv(forecast_path)
            lines += ["Aktuelle Zinspfade (Prozent p.a.):", "",
                      "| Horizont | Struktur | Direct Ridge | Markt-Fallback | Ensemble |",
                      "|---:|---:|---:|---:|---:|"]
            for row in forecast.itertuples():
                lines.append(f"| {row.horizon}Q | {row.structural:.2f} | {row.direct:.2f} | {row.market:.2f} | {row.ensemble:.2f} |")
            lines.append("")
    if fits:
        for result in fits:
            folder = out / result["region"]
            (folder / "structural_fit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if {result["region"] for result in fits} >= {"EA", "US"}:
            from .report import create_v4_policy_rate_history, create_v4_shock_history
            create_v4_shock_history(out, panels[0].as_of)
            create_v4_policy_rate_history(out, panels[0].as_of)
            lines += ["## Historischer Demand-/Supply-Verlauf", "",
                      "Die Kurven zeigen latente Zustände geteilt durch die geschätzte "
                      "Standardabweichung der Quartalsinnovation. Durchgezogen: gefiltert "
                      "mit Daten bis zum jeweiligen Quartal; gestrichelt: mit späteren Daten "
                      "rückblickend geglättet. Die Historie enthält überwiegend heute revidierte Werte.", "",
                      "![Demand- und Supply-Zustände im Zeitverlauf](shock_history.png)", "",
                      "[Grafik als PDF](shock_history.pdf)", "",
                      "## Leitzinsverlauf und nächste drei Quartale", "",
                      "Durchgezogen sind die beobachteten Quartalsendwerte: EZB-Einlagezins "
                      "und effektive Federal Funds Rate des letzten Quartalsmonats. "
                      "Gestrichelt ist der bedingte strukturelle V4-Basispfad für drei "
                      "Quartale. Er ist weder ein Ensemblepfad noch eine Zusage der Zentralbank.", "",
                      "![Historische Leitzinsen und V4-Projektion](policy_rate_history.png)", "",
                      "[Zinsgrafik als PDF](policy_rate_history.pdf)", ""]
    if gates:
        (out / "release_gates.json").write_text(json.dumps(dict(gates), indent=2), encoding="utf-8")
        translations = {
            "strict provider-vintage histories are incomplete": "Strikte Provider-Vintages sind unvollständig.",
            "posterior medians with factor uncertainty are incomplete": "Posterior-Mediane mit integrierter Faktorunsicherheit fehlen.",
            "optimizer convergence or parameter-bound criterion failed": "Mindestens eine Schätzung liegt an einer Parametergrenze oder ist nicht konvergiert.",
            "nested block stability tests are missing": "Verschachtelte Blockstabilitätstests fehlen.",
            "strict nested forecast metrics are missing": "Strikte verschachtelte Prognosemetriken fehlen.",
            "CRPS, log score and interval coverage are missing": "CRPS, Log Score und Intervallabdeckung fehlen.",
            "the delayed supply pass-through state is incomplete": "Der getrennte verzögerte Supply-Passthrough-Zustand fehlt.",
            "the slow r-star state is incomplete": "Der langsame r*-Zustand ist noch nicht in den strukturellen Zustandsraum integriert.",
            "the censored effective-lower-bound measurement is incomplete": "Die zensierte Messgleichung an der effektiven Zinsuntergrenze fehlt.",
            "hierarchical cross-region estimation is incomplete": "Die gemeinsame hierarchische EA-/US-Posterior-Schätzung fehlt.",
            "OIS/futures and policy-survey adapters are incomplete": "OIS/Futures- und Policy-Survey-Adapter fehlen.",
            "price-quantity anchors are incomplete": "Preis-Mengen-Anker sind unvollständig.",
            "three-month oil sign restrictions fail with the available quantity proxy": "Die Drei-Monats-Vorzeichenrestriktionen des Ölmoduls scheitern mit dem verfügbaren Mengenproxy.",
            "empirical density coverage is materially miscalibrated": "Die empirische Abdeckung der Dichteprognosen ist materiell fehlkalibriert.",
            "one or more indicator blocks fail stability/improvement gates": "Mindestens ein Indikatorblock verfehlt Stabilitäts- oder Verbesserungsgrenze.",
            "EA ensemble does not beat every best standalone primary horizon by 3%": "Das EA-Ensemble schlägt den jeweils besten Einzelbenchmark nicht an jedem Primärhorizont um 3 %.",
            "US ensemble does not beat every best standalone primary horizon by 3%": "Das US-Ensemble schlägt den jeweils besten Einzelbenchmark nicht an jedem Primärhorizont um 3 %.",
        }
        lines += ["## Freigabe", "", f"Status: **{gates['status']}**.", ""] + [f"- {translations.get(reason, reason)}" for reason in gates["reasons"]]
        lines += ["", "Solange ein Punkt offen ist, bleiben sämtliche Dateien unter `outputs/v4_candidate`; V3 bleibt der Strukturbenchmark.", ""]
    metrics_path = out / "backtest_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        primary = metrics.query("phase == 'all' and horizon in [1, 2, 4]")
        lines += ["## Vollständiger Pseudo-Echtzeit-Backtest", "",
                  "Die Kernvariablen verwenden konservative Veröffentlichungsfristen (90 Tage für BIP/Preise, 31 Tage für US-Zinsaggregate); Faktoren verwenden ihre Release-Masken. Ensemblegewichte nutzen nur bereits veröffentlichte Zielwerte. Die Historien sind überwiegend heute revidiert. RMSE des Endquartalszinses:", "",
                  "| Region | Horizont | Bestes Modell | RMSE | V4 Struktur | Markt-Fallback |",
                  "|---|---:|---|---:|---:|---:|"]
        for (region, horizon), group in primary.groupby(["region", "horizon"]):
            best = group.loc[group.rmse.idxmin()]
            structural = group.loc[group.model.eq("structural"), "rmse"]
            market = group.loc[group.model.eq("market"), "rmse"]
            lines.append(f"| {region} | {horizon}Q | {best.model} | {best.rmse:.3f} | "
                         f"{structural.iloc[0] if len(structural) else np.nan:.3f} | "
                         f"{market.iloc[0] if len(market) else np.nan:.3f} |")
        lines += ["", "Der Backtest wählt kein Modell nachträglich aus; die Tabelle dokumentiert, dass ein gemeinsamer Gewinner für beide Regionen derzeit fehlt.", ""]
    (out / "ERGEBNISSE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / "ERGEBNISSE.md"
