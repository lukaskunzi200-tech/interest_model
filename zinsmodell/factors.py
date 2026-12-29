"""Release-aware data bridge from public indicators to two macro shocks.

Raw indicators never enter the Taylor rule.  They are assigned ex ante to a
demand block, a supply block, an oil-identification helper, or a policy/control
block.  Each macro block is compressed to one dynamic factor.  The resulting
conditional shock means are passed to the deliberately small NK model through
its existing factor interface.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
ECB = "https://data-api.ecb.europa.eu/service/data/"
GSCPI = "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"


@dataclass(frozen=True)
class SeriesSpec:
    name: str
    regions: tuple[str, ...]
    role: str
    provider: str
    url: str
    params: Mapping[str, str]
    frequency: str
    transform: str
    direction: float
    release_lag_days: int
    units: str
    priority: int = 1
    factor_input: bool = True
    description: str = ""


def _fred(name, series, regions, role, frequency="M", transform="level",
          direction=1., lag=10, units="index", priority=1,
          factor_input=True, description=""):
    return SeriesSpec(name, tuple(regions), role, "fred", FRED,
                      {"id": series, "cosd": "1997-01-01"}, frequency,
                      transform, direction, lag, units, priority, factor_input,
                      description)


def _estat(name, dataset, params, role, transform, direction, lag, units,
           priority=1):
    p = {"lang": "EN", "sinceTimePeriod": "1997-01", **params}
    return SeriesSpec(name, ("EA",), role, "eurostat", EUROSTAT + dataset, p,
                      "M", transform, direction, lag, units, priority, True)


def _ecb(name, flow, key, role, transform="level", direction=1., lag=2,
         units="percent", priority=1, factor_input=True, frequency="D"):
    return SeriesSpec(name, ("EA",), role, "ecb", ECB + flow + "/" + key,
                      {"startPeriod": "1997-01-01", "format": "csvdata",
                       "includeHistory": "false"}, frequency, transform, direction,
                      lag, units, priority, factor_input)


DEFAULT_REGISTRY = (
    _fred("brent", "DCOILBRENTEU", ("EA", "US"), "oil_input", "D",
          "log_diff_1", 1, 0, "USD per barrel", factor_input=False,
          description="Price leg of the oil sign-restricted VAR"),
    _fred("oil_deflator", "CPIAUCSL", ("EA", "US"), "oil_input", "M",
          "level", 1, 15, "US CPI index", factor_input=False,
          description="Deflator for the dollar Brent price"),
    _fred("oil_activity", "IGREA", ("EA", "US"), "oil_input", "M",
          "level", 1, 70, "global real activity index", factor_input=False,
          description="Dallas Fed global real economic activity index"),
    SeriesSpec("oil_production", ("EA", "US"), "oil_input", "eia_xls",
               "https://www.eia.gov/dnav/pet/hist_xls/WCRFPUS2w.xls", {}, "W",
               "log_diff_1", 1., 5, "thousand barrels per day", 1, False,
               "Observable production leg; US series is a public proxy for timely global supply"),
    SeriesSpec("oil_stocks", ("EA", "US"), "oil_input", "eia_xls",
               "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls", {}, "W",
               "log_diff_1", 1., 5, "thousand barrels", 1, False,
               "Observable inventory leg of the oil VAR"),
    SeriesSpec("gscpi", ("EA", "US"), "supply", "gscpi_xls", GSCPI, {}, "M",
               "level", 1., 5, "standard deviations", 1, True,
               "NY Fed demand-adjusted global supply-chain pressure index"),
    _fred("food_prices", "PFOODINDEXM", ("EA", "US"), "supply", transform="log_diff_3_ann",
          lag=10, units="IMF commodity index", priority=2),
    _fred("us_real_consumption", "PCEC96", ("US",), "demand",
          transform="log_diff_3_ann", lag=35, units="real SAAR", priority=1),
    _fred("us_retail", "RSAFS", ("US",), "demand",
          transform="log_diff_3_ann", lag=16, units="million USD", priority=1),
    _fred("us_industrial_production", "INDPRO", ("US",), "demand",
          transform="log_diff_3_ann", lag=20, units="index", priority=1),
    _fred("us_payrolls", "PAYEMS", ("US",), "demand",
          transform="log_diff_3_ann", lag=8, units="thousand persons", priority=1),
    _fred("us_initial_claims", "ICSA", ("US",), "demand", "W",
          "log_diff_1", -1., 5, "claims", 1),
    _fred("us_unemployed", "UNEMPLOY", ("US",), "derived", transform="level",
          lag=8, units="thousand persons", factor_input=False),
    _fred("us_vacancies", "JTSJOL", ("US",), "derived", transform="level",
          lag=40, units="thousand vacancies", factor_input=False),
    _fred("us_loan_demand", "DRSDCILM", ("US",), "demand", "Q", "level",
          1., 35, "net percent stronger demand", 1),
    _fred("us_credit_standards", "DRTSCILM", ("US",), "demand", "Q", "level",
          -1., 35, "net percent tightening", 1),
    _fred("us_anfci", "ANFCI", ("US",), "demand", "W", "level",
          -1., 7, "standard deviations", 1),
    SeriesSpec("us_ebp", ("US",), "demand", "csv",
               "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv",
               {}, "M", "level", -1., 5, "percentage points", 2, True,
               "Excess Bond Premium; positive values mean tighter risk appetite"),
    _fred("vix", "VIXCLS", ("EA", "US"), "control", "D", "level",
          1., 0, "annualized implied volatility", 2, False),
    _fred("us_inflation_compensation", "T5YIE", ("US",), "control", "D", "level",
          1., 0, "percent", 2, False),
    _fred("us_wage_tracker", "FRBATLWGT3MMAUMHWGO", ("US",), "control", "M",
          "level", 1., 15, "percent year over year", 2, False),
    _fred("us_trimmed_mean_pce", "PCETRIM12M159SFRBDAL", ("US",), "control", "M",
          "level", 1., 30, "percent year over year", 1, False),
    _fred("us_median_cpi", "MEDCPIM158SFRBCLE", ("US",), "control", "M",
          "level", 1., 15, "percent annualized", 1, False),
    SeriesSpec("us_inflation_shock_momentum", ("US",), "control", "named_csv",
               "https://www.frbsf.org/wp-content/uploads/ISMI-figure2-full-series.csv",
               {"column": "Inflation Shock Momentum Index"}, "M", "level", 1., 35,
               "share difference", 1, False,
               "SF Fed Inflation Shock Momentum Index; current history is revised"),
    _fred("us_eci_wages", "ECIWAG", ("US",), "control", "Q",
          "log_diff_12", 1., 35, "index", 2, False),
    SeriesSpec("us_cie", ("US",), "control", "csv",
               "https://www.federalreserve.gov/econres/notes/feds-notes/"
               "FEDS-Note-2873-cie-data.csv", {}, "Q", "level", 1., 17,
               "percent", 1, False, "Federal Reserve common inflation expectations"),
    SeriesSpec("us_rstar", ("US",), "control", "rstar_csv",
               "https://www.federalreserve.gov/econres/notes/feds-notes/"
               "rstar-values-feds-note.csv", {"column": "US"}, "Q", "level", 1.,
               35, "real percent", 1, False, "Real-time global longer-run neutral rate"),
    SeriesSpec("ea_rstar", ("EA",), "control", "rstar_csv",
               "https://www.federalreserve.gov/econres/notes/feds-notes/"
               "rstar-values-feds-note.csv", {"column": "EA"}, "Q", "level", 1.,
               35, "real percent", 1, False, "Real-time global longer-run neutral rate"),
    SeriesSpec("us_spf_growth", ("US",), "control", "spf_xlsx",
               "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
               "survey-of-professional-forecasters/data-files/files/Mean_RGDP_Growth.xlsx",
               {}, "Q", "level", 1., 45, "annualized percent", 2, False,
               "Philadelphia Fed SPF mean next-quarter real GDP growth"),
    _fred("us_yield_3m", "DGS3MO", ("US",), "policy", "D", "level",
          1., 0, "percent", 1, False),
    _fred("us_yield_6m", "DGS6MO", ("US",), "policy", "D", "level",
          1., 0, "percent", 1, False),
    _fred("us_yield_1y", "DGS1", ("US",), "policy", "D", "level",
          1., 0, "percent", 1, False),
    _fred("us_yield_2y", "DGS2", ("US",), "policy", "D", "level",
          1., 0, "percent", 1, False),
    _fred("ea_gas", "PNGASEUUSDM", ("EA",), "supply", transform="log_diff_3_ann",
          lag=10, units="USD per MMBtu", priority=1),
    _estat("ea_industrial_production", "sts_inpr_m",
           {"geo": "EA21", "indic_bt": "PRD", "nace_r2": "B-D",
            "s_adj": "SCA", "unit": "I21"}, "demand", "log_diff_3_ann",
           1., 40, "2021=100", 1),
    _estat("ea_retail", "sts_trtu_m",
           {"geo": "EA21", "indic_bt": "VOL_SLS", "nace_r2": "G47",
            "s_adj": "SCA", "unit": "I21"}, "demand", "log_diff_3_ann",
           1., 40, "2021=100", 1),
    _estat("ea_unemployment", "une_rt_m",
           {"geo": "EA21", "s_adj": "SA", "age": "TOTAL",
            "unit": "PC_ACT", "sex": "T"}, "demand", "change_3",
           -1., 35, "percent of labour force", 1),
    _estat("ea_ppi_intermediate", "sts_inpp_m",
           {"geo": "EA21", "indic_bt": "PRC_PRR", "nace_r2": "MIG_ING",
            "s_adj": "NSA", "unit": "I21"}, "supply", "log_diff_3_ann",
           1., 40, "2021=100", 1),
    _estat("ea_ppi_energy", "sts_inpp_m",
           {"geo": "EA21", "indic_bt": "PRC_PRR", "nace_r2": "MIG_NRG",
            "s_adj": "NSA", "unit": "I21"}, "supply", "log_diff_3_ann",
           1., 40, "2021=100", 1),
    _ecb("ea_ciss", "CISS", "D.U2.Z0Z.4F.EC.SS_CIN.IDX", "demand", "level",
         -1., 3, "index", 1),
    _ecb("ea_loan_demand", "BLS",
         "Q.U2.ALL.O.E.Z.B3.ZZ.D.WFNET", "demand", "level", 1., 30,
         "net percent stronger demand", 1, True, "Q"),
    _ecb("ea_credit_standards", "BLS",
         "Q.U2.ALL.O.E.Z.B3.ST.S.WFNET", "demand", "level", -1., 30,
         "net percent tightening", 1, True, "Q"),
    _ecb("ea_wage_tracker", "EWT",
         "Q.U2.N.WT.INWS._T.4F0.GY", "control", "level", 1., 35,
         "percent year over year", 2, False, "Q"),
    _ecb("ea_pcci", "ICP", "M.U2.N.PCCI00.3.3MM", "control", "level", 1., 35,
         "annualized percent, three-month moving average", 1, False, "M"),
    _ecb("ea_pccix", "ICP", "M.U2.N.PCCIXE.3.3MM", "control", "level", 1., 35,
         "annualized percent, three-month moving average", 1, False, "M"),
    _ecb("ea_spf_growth", "SPF",
         "Q.U2.RGDP.POINT.P9M.Q.AVG", "control", "level", 1., 35,
         "percent per annum", 2, False, "Q"),
    _ecb("ea_yield_3m", "YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M", "policy"),
    _ecb("ea_yield_6m", "YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_6M", "policy"),
    _ecb("ea_yield_1y", "YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_1Y", "policy"),
    _ecb("ea_yield_2y", "YC", "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y", "policy"),
)


def registry_dict(registry=DEFAULT_REGISTRY):
    return {s.name: s for s in registry}


def _session():
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    return session


def _parse_eurostat(raw):
    j = json.loads(raw)
    ids, sizes = j["id"], j["size"]
    if any(n != 1 for k, n in zip(ids, sizes) if k != "time"):
        raise ValueError("Eurostat factor query returned multiple series")
    times = j["dimension"]["time"]["category"]["index"]
    if isinstance(times, list):
        times = {x: i for i, x in enumerate(times)}
    values = j.get("value", {})
    value = lambda i: values.get(str(i), np.nan) if isinstance(values, dict) else values[i]
    return pd.Series({k: value(i) for k, i in times.items()}, dtype=float)


def _parse_download(spec, raw):
    if spec.provider == "eurostat":
        s = _parse_eurostat(raw)
        idx = pd.PeriodIndex(s.index, freq="M").to_timestamp("M")
        s = pd.Series(s.to_numpy(float), index=idx)
    elif spec.provider in ("fred", "csv", "ecb"):
        frame = pd.read_csv(io.BytesIO(raw))
        if spec.provider == "ecb":
            dates, values = frame["TIME_PERIOD"], frame["OBS_VALUE"]
        else:
            dates, values = frame.iloc[:, 0], frame.iloc[:, 1]
        if spec.provider == "ecb" and spec.frequency == "Q":
            idx = pd.PeriodIndex(dates.astype(str).str.replace("-Q", "Q"),
                                 freq="Q").to_timestamp(how="start")
        else:
            idx = pd.to_datetime(dates, errors="coerce")
        s = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=idx)
    elif spec.provider == "gscpi_xls":
        frame = pd.read_excel(io.BytesIO(raw), sheet_name="GSCPI Monthly Data",
                              engine="xlrd")
        idx = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
        s = pd.Series(pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(), index=idx)
    elif spec.provider == "eia_xls":
        frame = pd.read_excel(io.BytesIO(raw), sheet_name="Data 1", header=2,
                              engine="xlrd")
        idx = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
        s = pd.Series(pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(), index=idx)
    elif spec.provider == "named_csv":
        frame = pd.read_csv(io.BytesIO(raw))
        idx = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
        s = pd.Series(pd.to_numeric(frame[str(spec.params["column"])],
                                    errors="coerce").to_numpy(), index=idx)
    elif spec.provider == "rstar_csv":
        frame = pd.read_csv(io.BytesIO(raw))
        value = frame[str(spec.params["column"])]
        year = np.floor(frame["date_h"].astype(float)).astype(int)
        quarter = np.where(frame["date_h"].astype(float) % 1 == 0, 1, 3)
        idx = pd.PeriodIndex(year.astype(str) + "Q" + quarter.astype(str),
                             freq="Q").to_timestamp(how="end").normalize()
        s = pd.Series(pd.to_numeric(value, errors="coerce").to_numpy(), index=idx)
    elif spec.provider == "spf_xlsx":
        frame = pd.read_excel(io.BytesIO(raw), sheet_name="Mean_Growth",
                              engine="openpyxl")
        idx = pd.PeriodIndex(
            frame["YEAR"].astype(int).astype(str) + "Q" +
            frame["QUARTER"].astype(int).astype(str), freq="Q").to_timestamp()
        s = pd.Series(pd.to_numeric(frame["DRGDP3"], errors="coerce").to_numpy(),
                      index=idx)
    else:
        raise ValueError(f"Unknown provider {spec.provider}")
    s = s[~s.index.isna()].dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = spec.name
    return s


def _reference_period(date, frequency):
    if frequency == "Q":
        return date.to_period("Q")
    if frequency == "M":
        return date.to_period("M")
    return None


def _availability(date, frequency, lag):
    period = _reference_period(date, frequency)
    # FRED quarterly survey dates denote the beginning of the reporting
    # quarter. Monthly macro dates denote a reference month and become usable
    # only after that month ends.
    if frequency == "Q":
        base = date.normalize()
    else:
        base = period.end_time.normalize() if period is not None else date.normalize()
    return base + timedelta(days=lag)


def fetch_factor_data(snapshot: Path, as_of: str, registry=DEFAULT_REGISTRY):
    """Archive unmodified responses and parsed values in a base-data snapshot."""
    raw_dir, parsed_dir = snapshot / "factors_raw", snapshot / "factors_parsed"
    raw_dir.mkdir(exist_ok=True); parsed_dir.mkdir(exist_ok=True)
    cutoff = pd.Timestamp(as_of)
    entries, errors = {}, {}
    for spec in registry:
        try:
            response = _session().get(spec.url, params=dict(spec.params), timeout=180)
            response.raise_for_status()
            raw = response.content
            suffix = "json" if spec.provider == "eurostat" else (
                "xlsx" if spec.provider == "spf_xlsx" else
                "xls" if spec.provider.endswith("xls") else "csv")
            (raw_dir / f"{spec.name}.{suffix}").write_bytes(raw)
            series = _parse_download(spec, raw)
            series = series[series.index <= cutoff]
            if series.empty:
                raise ValueError("no observations at cutoff")
            available = [_availability(x, spec.frequency, spec.release_lag_days)
                         for x in series.index]
            parsed = pd.DataFrame({"date": series.index, "value": series.to_numpy(),
                                   "available_at": available})
            parsed.to_csv(parsed_dir / f"{spec.name}.csv", index=False)
            entries[spec.name] = {
                **asdict(spec), "regions": list(spec.regions), "params": dict(spec.params),
                "resolved_url": response.url, "sha256": hashlib.sha256(raw).hexdigest(),
                "observations": len(series), "first": str(series.index.min().date()),
                "last": str(series.index.max().date()),
                "last_available_at": str(max(available).date()),
            }
        except Exception as exc:  # Optional public research series may move.
            errors[spec.name] = f"{type(exc).__name__}: {exc}"
    if not entries:
        raise RuntimeError("No factor series could be downloaded")
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["factor_data"] = {
        "registry_version": 1, "series": entries, "errors": errors,
        "vintage_mode": "archived-current-values-with-release-lags",
        "vintage_warning": (
            "The snapshot is immutable and release-lag aware. Historical values are the "
            "values served at retrieval time unless a provider included revision history."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest["factor_data"]


def _monthly_raw(snapshot, spec, as_of):
    path = snapshot / "factors_parsed" / f"{spec.name}.csv"
    if not path.exists():
        return pd.Series(dtype=float, name=spec.name)
    frame = pd.read_csv(path, parse_dates=["date", "available_at"])
    frame = frame[frame.available_at <= pd.Timestamp(as_of)]
    if frame.empty:
        return pd.Series(dtype=float, name=spec.name)
    index = frame.date.dt.to_period("M")
    values = pd.Series(frame.value.to_numpy(float), index=index)
    method = "last" if spec.role == "policy" else "mean"
    values = values.groupby(level=0).last() if method == "last" else values.groupby(level=0).mean()
    values.name = spec.name
    return values


def _monthly_availability(snapshot, spec, as_of):
    path = Path(snapshot) / "factors_parsed" / f"{spec.name}.csv"
    if not path.exists():
        return pd.Series(dtype="datetime64[ns]", name=spec.name)
    frame = pd.read_csv(path, parse_dates=["date", "available_at"])
    frame = frame[frame.available_at <= pd.Timestamp(as_of)]
    if frame.empty:
        return pd.Series(dtype="datetime64[ns]", name=spec.name)
    result = pd.Series(frame.available_at.to_numpy(),
                       index=frame.date.dt.to_period("M"))
    result = result.groupby(level=0).max()
    result.name = spec.name
    return result


def transform_series(series, transform):
    series = pd.to_numeric(series, errors="coerce").astype(float)
    if transform == "level":
        return series
    if transform == "change_1":
        return series.diff()
    if transform == "change_3":
        return series.diff(3)
    if (series.dropna() <= 0).any():
        raise ValueError(f"{series.name}: logarithmic transform requires positive data")
    log = np.log(series)
    if transform == "log_diff_1":
        return 100 * log.diff()
    if transform == "log_diff_3_ann":
        return 400 * log.diff(3)
    if transform == "log_diff_12":
        return 100 * log.diff(12)
    raise ValueError(f"Unknown transform {transform}")


def identify_oil_shocks(raw, lags=2, draws=600, seed=9217,
                        sign_horizon=1, return_distribution=False):
    """Return sign-restricted oil-demand and adverse-supply innovations.

    The reduced-form VAR uses price, production, activity and inventories. On
    impact, oil demand raises price, production and activity; adverse supply
    raises price and lowers production and activity. Inventories help the VAR
    but receive no hard sign restriction. Median accepted rotations are used.
    """
    needed = ["price", "production", "activity", "stocks"]
    if any(k not in raw for k in needed):
        raise ValueError("Oil VAR requires price, production, activity and stocks")
    x = pd.concat({
        "price": 100 * np.log(raw["price"]).diff(),
        "production": 100 * np.log(raw["production"]).diff(),
        "activity": raw["activity"].diff(),
        "stocks": 100 * np.log(raw["stocks"]).diff(),
    }, axis=1).dropna()
    if len(x) < max(60, 12 * lags):
        raise ValueError("Insufficient complete oil VAR history")
    y = x.to_numpy(); rows, targets = [], []
    for t in range(lags, len(y)):
        rows.append(np.r_[1., *(y[t-j-1] for j in range(lags))]); targets.append(y[t])
    X, Y = np.asarray(rows), np.asarray(targets)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    residual = Y - X @ coef
    covariance = np.cov(residual.T) + np.eye(4) * 1e-9
    root = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(seed); demand, supply = [], []
    if sign_horizon < 1:
        raise ValueError("Oil sign horizon must be positive")
    companion = np.zeros((4 * lags, 4 * lags))
    for lag in range(lags):
        companion[:4, 4*lag:4*(lag+1)] = coef[1+4*lag:1+4*(lag+1)].T
    if lags > 1:
        companion[4:, :-4] = np.eye(4 * (lags - 1))
    demand_sign = np.array([1., 1., 1.]); supply_sign = np.array([1., -1., -1.])
    for _ in range(draws):
        q, r = np.linalg.qr(rng.normal(size=(4, 4)))
        q *= np.sign(np.diag(r))[None, :]
        impact = root @ q
        candidates = []
        for signs in (demand_sign, supply_sign):
            matches = []
            for j in range(4):
                for orientation in (1., -1.):
                    response = np.r_[orientation * impact[:, j], np.zeros(4*(lags-1))]
                    margins = []
                    for _h in range(sign_horizon):
                        margins.extend(signs * response[:3])
                        response = companion @ response
                    margins = np.asarray(margins)
                    if np.all(margins > 0):
                        matches.append((float(margins.min()), j, orientation))
            candidates.append(max(matches, default=None))
        if candidates[0] is None or candidates[1] is None or candidates[0][1] == candidates[1][1]:
            continue
        shocks = np.linalg.solve(impact, residual.T).T
        demand.append(candidates[0][2] * shocks[:, candidates[0][1]])
        supply.append(candidates[1][2] * shocks[:, candidates[1][1]])
    if len(demand) < 20:
        raise ValueError("Oil VAR sign restrictions admitted too few rotations")
    index = x.index[lags:]
    demand_draws, supply_draws = np.asarray(demand), np.asarray(supply)
    result = pd.DataFrame({"oil_demand": np.median(demand_draws, axis=0),
                           "oil_supply": np.median(supply_draws, axis=0)}, index=index)
    center, scale = result.mean(), result.std(ddof=0)
    result = (result - center) / scale
    bands = pd.DataFrame(index=index)
    for name, values in (("oil_demand", demand_draws), ("oil_supply", supply_draws)):
        standardized = (values - center[name]) / scale[name]
        for label, quantile in (("p16", .16), ("p50", .5), ("p84", .84)):
            bands[f"{name}_{label}"] = np.quantile(standardized, quantile, axis=0)
    diagnostics = {
        "accepted_rotations": len(demand), "requested_rotations": draws,
        "sign_horizon_months": sign_horizon,
        "mean_rotation_interval_width": {
            name: float((bands[f"{name}_p84"] - bands[f"{name}_p16"]).mean())
            for name in ("oil_demand", "oil_supply")},
        "point_summary": "rotation median; uncertainty retained separately",
    }
    result.attrs["identification"] = diagnostics
    if return_distribution:
        return result, bands, diagnostics
    return result


def _em_rank_one(z, iterations=100):
    missing = ~np.isfinite(z); filled = np.where(missing, 0., z)
    for _ in range(iterations):
        u, s, vt = np.linalg.svd(filled, full_matrices=False)
        reconstruction = np.outer(u[:, 0] * s[0], vt[0])
        updated = np.where(missing, reconstruction, z)
        if np.nanmax(np.abs(updated - filled)) < 1e-7:
            filled = updated; break
        filled = updated
    return filled


def fit_dynamic_factor(frame, min_obs=36, clip=6., series_weights=None):
    """Two-step one-factor DFM with EM-PCA loadings and Kalman filtering."""
    usable = [c for c in frame if frame[c].notna().sum() >= min_obs and frame[c].std() > 0]
    if not usable:
        raise ValueError("No factor input has enough observations")
    x = frame[usable].astype(float)
    mean, scale = x.mean(), x.std(ddof=0)
    z = ((x - mean) / scale).clip(-clip, clip)
    clipped = int((((x - mean) / scale).abs() > clip).sum().sum())
    filled = _em_rank_one(z.to_numpy())
    weights = pd.Series(1., index=usable)
    if series_weights is not None:
        supplied = pd.Series(series_weights, dtype=float)
        weights.update(supplied.reindex(usable).dropna())
    if (weights <= 0).any() or not np.isfinite(weights).all():
        raise ValueError("Dynamic-factor series weights must be finite and positive")
    weighted = filled * np.sqrt(weights.to_numpy())[None, :]
    u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
    score = u[:, 0] * singular[0]
    loading = vt[0].copy()
    if loading.sum() < 0:
        score *= -1; loading *= -1
    score = (score - score.mean()) / max(score.std(), 1e-12)
    loading = np.array([np.dot(filled[:, j], score) / np.dot(score, score)
                        for j in range(filled.shape[1])])
    rho = float(np.clip(np.dot(score[:-1], score[1:]) /
                        max(np.dot(score[:-1], score[:-1]), 1e-12), -.95, .95))
    residual = filled - np.outer(score, loading)
    rdiag = np.maximum(np.mean(residual ** 2, axis=0), .05)
    qvar = max(1. - rho ** 2, .05)
    filtered, variances = [], []
    state, variance = 0., 1.
    raw_z = z.to_numpy()
    for row in raw_z:
        state, variance = rho * state, rho * rho * variance + qvar
        observed = np.isfinite(row)
        if observed.any():
            h, r = loading[observed], rdiag[observed]
            precision = 1. / variance + np.sum(h * h / r)
            updated_var = 1. / precision
            state = updated_var * (state / variance + np.sum(h * row[observed] / r))
            variance = updated_var
        filtered.append(state); variances.append(variance)
    result = pd.Series(filtered, index=frame.index, name="factor")
    stats = {
        "columns": usable, "mean": mean[usable].to_dict(),
        "scale": scale[usable].to_dict(), "loadings": dict(zip(usable, loading)),
        "idiosyncratic_variance": dict(zip(usable, rdiag)), "rho": rho,
        "factor_variance": variances[-1],
        "factor_variance_path": [float(value) for value in variances],
        "clipped_observations": clipped,
        "series_weights": weights.to_dict(),
        "observations": len(frame), "method": "EM rank-one PCA plus AR(1) Kalman filter",
    }
    return result, stats


@dataclass
class FactorPanel:
    region: str
    as_of: str
    transformed: pd.DataFrame
    monthly_factors: pd.DataFrame
    quarterly_factors: pd.DataFrame
    controls: pd.DataFrame
    policy: pd.DataFrame
    availability: pd.DataFrame
    metadata: dict

    @property
    def mapping_template(self):
        return {
            "demand_factor": {"shock": "demand", "coefficient": 0.},
            "supply_factor": {"shock": "supply", "coefficient": 0.},
        }

    def future_factor_paths(self, obs_end, horizon):
        quarters = pd.period_range(pd.Period(obs_end, freq="Q") + 1,
                                   periods=horizon, freq="Q")
        months = pd.period_range(quarters[0].asfreq("M", "start"),
                                 quarters[-1].asfreq("M", "end"), freq="M")
        output = {}
        for block in ("demand", "supply"):
            name = block + "_factor"; known = self.monthly_factors[name]
            rho = self.metadata["blocks"][block]["rho"]
            state = float(known.iloc[-1]); last = known.index[-1]
            values = {}
            for month in months:
                if month in known.index and month <= last:
                    state = float(known.loc[month])
                else:
                    state *= rho
                values[month] = state
            series = pd.Series(values)
            output[name] = series.groupby(series.index.asfreq("Q")).mean().reindex(quarters)
        return pd.DataFrame(output, index=quarters)

    def market_path(self, horizon):
        if self.policy.empty:
            return np.full(horizon, np.nan)
        prefix = self.region.lower()
        names = [f"{prefix}_yield_3m", f"{prefix}_yield_6m",
                 f"{prefix}_yield_1y", f"{prefix}_yield_2y"]
        maturity = np.array([1., 2., 4., 8.])
        latest = []
        for name in names:
            s = self.policy[name].dropna() if name in self.policy else pd.Series(dtype=float)
            latest.append(float(s.iloc[-1]) if len(s) else np.nan)
        valid = np.isfinite(latest)
        if not valid.any():
            return np.full(horizon, np.nan)
        return np.interp(np.arange(1, horizon + 1), maturity[valid],
                         np.asarray(latest)[valid])

    def save(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        self.transformed.to_csv(folder / "factor_inputs_monthly.csv", index_label="month")
        self.monthly_factors.to_csv(folder / "factor_indices_monthly.csv", index_label="month")
        self.quarterly_factors.to_csv(folder / "factor_indices_quarterly.csv", index_label="quarter")
        self.controls.to_csv(folder / "factor_controls_monthly.csv", index_label="month")
        self.policy.to_csv(folder / "policy_market_data_monthly.csv", index_label="month")
        self.availability.to_csv(folder / "factor_availability_monthly.csv",
                                 index_label="month")
        (folder / "factor_model.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")


def build_factor_panel(snapshot, region, as_of, config=None, registry=DEFAULT_REGISTRY):
    """Construct a release-lag-aware, ragged-edge factor panel for one region."""
    full_config = config or {}
    config = full_config.get("factor_model", full_config)
    specs = [s for s in registry if region in s.regions]
    raw = {s.name: _monthly_raw(Path(snapshot), s, as_of) for s in specs}
    availability = {s.name: _monthly_availability(Path(snapshot), s, as_of)
                    for s in specs}
    factor_names = {s.name for s in specs
                    if s.role in ("demand", "supply", "oil_input", "derived")}
    nonempty = [values for name, values in raw.items()
                if name in factor_names and len(values)]
    if not nonempty:
        raise ValueError(f"No archived factor data for {region}")
    start = min(s.index.min() for s in nonempty)
    end = pd.Timestamp(as_of).to_period("M")
    index = pd.period_range(start, end, freq="M")
    transformed, controls, policy = {}, {}, {}
    directions = {}
    by_name = {s.name: s for s in specs}
    for spec in specs:
        series = raw[spec.name].reindex(index)
        try:
            value = transform_series(series, spec.transform)
        except ValueError:
            continue
        if spec.role in ("demand", "supply") and spec.factor_input:
            transformed[spec.name] = spec.direction * value
            directions[spec.name] = spec.direction
        elif spec.role == "control":
            controls[spec.name] = value
        elif spec.role == "policy":
            policy[spec.name] = value
    if region == "US" and len(raw.get("us_vacancies", [])) and len(raw.get("us_unemployed", [])):
        ratio = raw["us_vacancies"].reindex(index) / raw["us_unemployed"].reindex(index)
        transformed["us_labor_tightness"] = ratio
        directions["us_labor_tightness"] = 1.
    oil_warning = None
    try:
        real_brent = (raw["brent"].reindex(index) /
                      raw["oil_deflator"].reindex(index) * 100.)
        oil = identify_oil_shocks({
            "price": real_brent,
            "production": raw["oil_production"].reindex(index),
            "stocks": raw["oil_stocks"].reindex(index),
            "activity": raw["oil_activity"].reindex(index),
        }, lags=int(config.get("oil_var_lags", 2)),
           draws=int(config.get("oil_rotation_draws", 600)),
           seed=int(full_config.get("seed", config.get("seed", 9217)))
                + (0 if region == "EA" else 1),
           sign_horizon=int(config.get("oil_sign_horizon_months", 1)))
        oil_identification = oil.attrs.get("identification", {})
        transformed["oil_demand"] = oil.oil_demand.reindex(index)
        transformed["oil_supply"] = oil.oil_supply.reindex(index)
        directions.update({"oil_demand": 1., "oil_supply": 1.})
    except (KeyError, ValueError) as exc:
        oil_warning = str(exc)
        oil_identification = {}
    frame = pd.DataFrame(transformed, index=index)
    block_columns = {
        # Derived labour tightness is an explicit demand signal.  V3 previously
        # created the ratio but then lost it because no registry row carries its
        # derived column name.
        "demand": [c for c in frame if (c in ("oil_demand", "us_labor_tightness") or by_name.get(c, SeriesSpec(
            c, (), "", "", "", {}, "M", "level", 1, 0, "")).role == "demand")],
        "supply": [c for c in frame if (c == "oil_supply" or by_name.get(c, SeriesSpec(
            c, (), "", "", "", {}, "M", "level", 1, 0, "")).role == "supply")],
    }
    monthly, metadata = {}, {"region": region, "as_of": str(as_of),
                             "vintage_mode": "archived-current-values-with-release-lags",
                             "blocks": {}, "oil_warning": oil_warning,
                             "oil_identification": oil_identification,
                             "registry": [asdict(s) | {"regions": list(s.regions),
                                                       "params": dict(s.params)} for s in specs]}
    try:
        factor_manifest = json.loads((Path(snapshot) / "manifest.json").read_text()).get(
            "factor_data", {})
        metadata["data_quality"] = {
            "download_errors": factor_manifest.get("errors", {}),
            "missing_in_as_of_month": [name for name, values in raw.items()
                                       if end not in values.index],
        }
    except (OSError, json.JSONDecodeError):
        metadata["data_quality"] = {"download_errors": {},
                                    "missing_in_as_of_month": []}
    for block, columns in block_columns.items():
        oriented = frame[columns]
        factor, stats = fit_dynamic_factor(
            oriented, min_obs=int(config.get("min_factor_observations", 36)),
            clip=float(config.get("factor_clip", 6.)))
        monthly[block + "_factor"] = factor
        metadata["blocks"][block] = stats
    monthly = pd.DataFrame(monthly, index=index)
    quarterly = monthly.groupby(monthly.index.asfreq("Q")).mean()
    return FactorPanel(region, str(as_of), frame, monthly, quarterly,
                       pd.DataFrame(controls, index=index),
                       pd.DataFrame(policy, index=index),
                       pd.DataFrame(availability, index=index), metadata)


def calibrate_bridge(obs, baseline_result, panel, config):
    """Ridge-calibrate theory-constrained conditional shock means."""
    from .model import NKModel
    p = np.asarray(baseline_result["params"])
    filtered = NKModel(obs, config["inflation_target"], baseline_result["sigma"]).filter(
        p, cov_type="none").filtered_state.T
    factors = panel.quarterly_factors.reindex(obs.index)
    mapping, diagnostics = {}, {}
    ridge = float(config.get("factor_model", {}).get("bridge_ridge", 25.))
    max_share = float(config.get("factor_model", {}).get("max_bridge_sd_share", .70))
    for j, block in enumerate(("demand", "supply")):
        name = block + "_factor"; x = factors[name].to_numpy(float)
        mean, scale = np.nanmean(x), np.nanstd(x)
        z = (x - mean) / max(scale, 1e-12)
        rho = p[3 + j]
        innovation = filtered[1:, j] - rho * filtered[:-1, j]
        valid = np.isfinite(z[1:]) & np.isfinite(innovation)
        if valid.sum() < 12:
            raise ValueError(f"Insufficient aligned observations for {block} bridge")
        raw_coef = float(np.dot(z[1:][valid], innovation[valid]) /
                         (np.dot(z[1:][valid], z[1:][valid]) + ridge))
        coefficient = max(0., raw_coef)
        cap = max_share * np.std(innovation[valid]) / max(np.std(z[1:][valid]), 1e-12)
        coefficient = min(coefficient, cap)
        mapping[name] = {"shock": block, "coefficient": coefficient}
        fitted = coefficient * z[1:][valid]
        diagnostics[block] = {
            "raw_ridge_coefficient": raw_coef, "coefficient": coefficient,
            "constrained_at_zero": raw_coef < 0, "cap": cap,
            "n": int(valid.sum()), "innovation_correlation": float(
                np.corrcoef(z[1:][valid], innovation[valid])[0, 1]) if valid.sum() > 2 else np.nan,
            "explained_variance_share": float(np.var(fitted) /
                                                max(np.var(innovation[valid]), 1e-12)),
        }
    return mapping, diagnostics


def fit_with_factors(obs, region, config, panel, warm=None, maxiter=None, starts=None,
                     sigma=1., penalty_weight=1.):
    """Fit V2, calibrate the two factor bridges, then refit the conditional model."""
    from .estimate import fit
    baseline = fit(obs, region, config, warm=warm, maxiter=maxiter, starts=starts,
                   sigma=sigma, penalty_weight=penalty_weight)
    mapping, bridge = calibrate_bridge(obs, baseline, panel, config)
    factors = panel.quarterly_factors.reindex(obs.index)
    result = fit(obs, region, config, warm=baseline["params"], maxiter=maxiter,
                 starts=starts, sigma=sigma, penalty_weight=penalty_weight,
                 factors=factors, factor_mapping=mapping)
    result["model_version"] = "v3-demand-supply-data-bridge"
    result["factor_model"] = {
        "enabled": True, "as_of": panel.as_of, "blocks": panel.metadata["blocks"],
        "oil_warning": panel.metadata.get("oil_warning"), "bridge": bridge,
        "baseline_objective": baseline["objective"],
    }
    panel.metadata["bridge"] = bridge
    panel.metadata["mapping"] = mapping
    result["baseline_params"] = baseline["params"]
    return result, baseline
