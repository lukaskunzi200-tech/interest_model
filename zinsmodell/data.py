"""Official data, immutable raw snapshots, causal quarterly transformations."""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
SPECS = {
    "us_rate": ("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "FEDFUNDS", "cosd": "1995-01-01"}, "Percent per annum, monthly mean", "M"),
    "us_effr": ("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "DFF", "cosd": "1995-01-01"}, "Effective federal funds rate, percent per annum, daily", "D"),
    "us_cpi": ("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "CPIAUCSL", "cosd": "1995-01-01"}, "CPI index, seasonally adjusted", "M"),
    "us_pce": ("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "PCEPI", "cosd": "1995-01-01"}, "PCE price index, seasonally adjusted", "M"),
    "us_gdp": ("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "GDPC1", "cosd": "1995-01-01"}, "Real GDP, chained dollars, SA annual rate", "Q"),
    "ea_rate": ("https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV", {"startPeriod": "1998-01-01", "format": "csvdata"}, "Deposit facility, percent per annum, change dates", "D"),
    "ea_hicp": (ESTAT + "prc_hicp_minr", {"lang": "EN", "geo": "EA", "coicop18": "TOTAL", "unit": "I25", "sinceTimePeriod": "1998-01"}, "Headline HICP, 2025=100, not seasonally adjusted, changing euro area composition", "M"),
    "ea_gdp": (ESTAT + "namq_10_gdp", {"lang": "EN", "geo": "EA", "na_item": "B1GQ", "s_adj": "SCA", "unit": "CLV20_MEUR", "sinceTimePeriod": "1995-Q1"}, "Real GDP, chain-linked 2020 EUR million, SA/calendar adjusted, changing euro area composition", "Q"),
}


def parse_estat(j: dict) -> pd.Series:
    """Require a single series: never silently average dimensions."""
    ids, sizes = j["id"], j["size"]
    if any(n != 1 for k, n in zip(ids, sizes) if k != "time"):
        raise ValueError("Eurostat response contains multiple series")
    times = j["dimension"]["time"]["category"]["index"]
    if isinstance(times, list):
        times = {k: i for i, k in enumerate(times)}
    values = j.get("value", {})
    def value(i):
        return values.get(str(i), np.nan) if isinstance(values, dict) else values[i]
    return pd.Series({k: value(i) for k, i in times.items()}, dtype=float).dropna()


def fetch(root: Path, as_of: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / "data" / "raw" / stamp
    folder.mkdir(parents=True)
    def one(item):
        name, (url, params, units, freq) = item
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        r = session.get(url, params=params, timeout=90)
        r.raise_for_status()
        raw = r.content
        suffix = "json" if "eurostat" in url else "csv"
        (folder / f"{name}.{suffix}").write_bytes(raw)
        if suffix == "json":
            j = r.json()
            s = parse_estat(j)
            index = pd.PeriodIndex(s.index.str.replace("-Q", "Q"), freq=freq)
            source_updated = j.get("updated")
        else:
            df = pd.read_csv(io.BytesIO(raw))
            if name == "ea_rate":
                s = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
                index = pd.DatetimeIndex(df["TIME_PERIOD"])
            else:
                s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
                index = pd.DatetimeIndex(df.iloc[:, 0])
                if freq != "D":
                    index = index.to_period(freq)
            source_updated = None
        s = pd.Series(s.to_numpy(), index=index, name=name).sort_index().dropna()
        cutoff = pd.Timestamp(as_of)
        s = s[s.index <= (cutoff if freq == "D" else cutoff.to_period(freq))]
        if s.empty or s.index.duplicated().any():
            raise ValueError(f"Empty or duplicate series: {name}")
        s.to_csv(folder / f"{name}_parsed.csv", index_label="date")
        return name, {"url": r.url, "units": units, "frequency": freq, "sha256": hashlib.sha256(raw).hexdigest(), "observations": len(s), "first": str(s.index.min()), "last": str(s.index.max()), "source_updated": source_updated}
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = dict(pool.map(one, SPECS.items()))
    manifest = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "as_of": as_of, "vintage_warning": "Current revised data, not historical real-time vintages", "series": entries}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Archive the external factor universe in the same immutable snapshot.
    # LATEST is only advanced after both the core and factor manifests exist.
    from .factors import fetch_factor_data
    fetch_factor_data(folder, as_of)
    (root / "data" / "LATEST").write_text(stamp, encoding="utf-8")
    return folder


def snapshot(root: Path) -> Path:
    return root / "data" / "raw" / (root / "data" / "LATEST").read_text().strip()


def read_series(folder: Path, name: str) -> pd.Series:
    d = pd.read_csv(folder / f"{name}_parsed.csv")
    freq = SPECS[name][3]
    idx = pd.DatetimeIndex(d["date"]) if freq == "D" else pd.PeriodIndex(d["date"], freq=freq)
    return pd.Series(d.iloc[:, 1].to_numpy(float), index=idx, name=name)


def monthly_quarters(s: pd.Series) -> pd.Series:
    s = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    q = s.groupby(s.index.asfreq("Q"))
    return q.mean().where(q.count() == 3)


def base_panel(folder: Path, region: str, as_of: str, inflation: str = "cpi") -> pd.DataFrame:
    """Keep GDP and prices before 1999 for causal trend/YoY warm-up."""
    cutoff = pd.Timestamp(as_of)
    if region == "EA":
        changes = read_series(folder, "ea_rate")
        # Policy rates remain in force until their next official change.
        daily = changes.reindex(pd.date_range(changes.index.min(), cutoff, freq="D")).ffill()
        qrate = daily.groupby(daily.index.to_period("Q")).mean()
        prices = read_series(folder, "ea_hicp")
        gdp = read_series(folder, "ea_gdp")
    else:
        qrate = monthly_quarters(read_series(folder, "us_rate"))
        prices = read_series(folder, "us_" + inflation)
        gdp = read_series(folder, "us_gdp")
    priceq = monthly_quarters(prices)
    # Geometric mean: exact additivity of quarterly log inflation in YoY measurement.
    logprice = monthly_quarters(np.log(prices))
    yoy = 100 * (logprice - logprice.shift(4))
    df = pd.concat({"rate": qrate, "inflation": yoy, "gdp": gdp, "price_index": priceq}, axis=1).sort_index()
    # Exclude unfinished calendar quarters even if a provider labels partial data.
    completed = cutoff.to_period("Q") - 1
    df = df.loc[:completed]
    return df


def causal_gap(gdp: pd.Series, trend: dict) -> pd.Series:
    """Fixed-hyperparameter local linear trend, filtered (never smoothed).

    Log GDP = local trend + transitory deviation. Initialized from first value,
    zero slope and diffuse finite uncertainty; no later observations are used.
    This statistical gap is not the flexible-price natural-output gap.
    """
    gdp = gdp.loc[gdp.first_valid_index():gdp.last_valid_index()]
    gdp = gdp.reindex(pd.period_range(gdp.index[0],gdp.index[-1],freq="Q"))
    if (gdp.dropna() <= 0).any():
        raise ValueError("GDP must be positive before log transformation")
    y = 100 * np.log(gdp.to_numpy())
    F = np.array([[1., 1.], [0., 1.]])
    Q = np.diag([trend["level_sd"] ** 2, trend["slope_sd"] ** 2])
    R = trend["cycle_sd"] ** 2
    a, P = np.array([y[0], 0.]), np.diag([100., 4.])
    gaps = []
    for i, val in enumerate(y):
        if i:
            a, P = F @ a, F @ P @ F.T + Q
        if not np.isfinite(val):
            gaps.append(np.nan)
            continue
        K = P[:, 0] / (P[0, 0] + R)
        a = a + K * (val - a[0])
        P = P - np.outer(K, P[0, :])
        gaps.append(val - a[0])
    return pd.Series(gaps, index=gdp.index, name="gap")


def observations(base: pd.DataFrame, config: dict, end=None) -> pd.DataFrame:
    b = base.loc[:end].copy() if end is not None else base.copy()
    b["gap"] = causal_gap(b["gdp"], config["trend"])
    obs = b.loc[config["start"]:, ["rate", "inflation", "gap"]]
    complete = obs.dropna()
    if complete.empty:
        raise ValueError("No fully observed quarter")
    # Preserve internal missing measurements for the Kalman filter (e.g. US CPI
    # October 2025); only trim edges to fully observed forecast origins.
    obs = obs.loc[complete.index[0]:complete.index[-1]]
    if len(obs) and not obs.index.equals(pd.period_range(obs.index[0], obs.index[-1], freq="Q")):
        raise ValueError("Internal quarterly data gaps: refusing to compress time")
    return obs


def realtime_observations(base, region, config, origin):
    """Conservative release proxy, not provider vintages.

    Keep the origin on the Kalman time grid, with unreleased measurements
    missing. GDP/prices are withheld for 90 days after quarter end; US monthly
    policy aggregates for 31 days. Never filter GDP before masking its releases.
    """
    origin = pd.Period(origin, freq="Q")
    cutoff = origin.end_time.normalize()
    b = base.loc[:origin].copy()
    ends = b.index.to_timestamp(how="end").normalize()
    for name in ("gdp", "inflation"):
        b.loc[ends + pd.Timedelta(days=90) > cutoff, name] = np.nan
    if region == "US":
        b.loc[ends + pd.Timedelta(days=31) > cutoff, "rate"] = np.nan
    b["gap"] = causal_gap(b.gdp, config["trend"]).reindex(b.index)
    result = b.loc[config["start"]:, ["rate", "inflation", "gap"]]
    complete = result.dropna()
    if complete.empty:
        raise ValueError("No released core measurements at forecast origin")
    return result.loc[complete.index[0]:].reindex(
        pd.period_range(complete.index[0], origin, freq="Q"))


def completed_prediction_history(predictions, as_of):
    """Only resolved policy targets; allow 31 days for monthly publication."""
    if predictions.empty:
        return predictions.copy()
    cutoff = (as_of.end_time.normalize() if isinstance(as_of, pd.Period)
              else pd.Timestamp(as_of))
    targets = pd.PeriodIndex(predictions.target, freq="Q")
    released = targets.to_timestamp(how="end").normalize() + pd.Timedelta(days=31)
    origins = pd.PeriodIndex(predictions.origin, freq="Q")
    return predictions[(released <= cutoff) & (origins < cutoff.to_period("Q"))].copy()


def latest_table(folder: Path, as_of: str) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        s = read_series(folder, name)
        rows.append({"series": name, "last_period": str(s.index[-1]), "value": s.iloc[-1], "units": SPECS[name][2]})
    return pd.DataFrame(rows)
