"""German report and standalone publication/export figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LABELS = {"rate": "Zins (% p. a.)", "inflation": "Inflation (%, Vorjahr)", "gap": "Statistische Outputlücke (%)"}


def display_values(values, variable):
    a = np.asarray(values)
    return 100*np.expm1(a/100) if variable == "inflation" else a


def savefig(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def table_md(df):
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "| " + " | ".join(["---"]*len(df.columns)) + " |"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join(lines)


def create_v4_shock_history(folder: Path, as_of: str):
    """Plot filtered and smoothed V4 macro states for both regions.

    Values are divided by their estimated quarterly innovation SD. This is a
    scale for the latent state, not a confidence interval or a causal attribution
    to any particular event.
    """
    regions = (("EA", "Euroraum"), ("US", "USA"))
    shocks = (("demand", "sd_d", "Demand", "#176b91"),
              ("supply", "sd_s", "Supply (positiv = Kostendruck)", "#c35b30"))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True, sharey="row")
    for col, (region, title) in enumerate(regions):
        states = pd.read_csv(folder / region / "shock_states.csv")
        params = pd.read_csv(folder / region / "parameters.csv").set_index("parameter")["estimate"]
        dates = pd.PeriodIndex(states["quarter"], freq="Q").to_timestamp(how="end").normalize()
        for row, (shock, sd_name, label, color) in enumerate(shocks):
            ax = axes[row, col]
            sd = float(params[sd_name])
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"Invalid {sd_name} for {region}")
            filtered = states[f"{shock}_filtered"].to_numpy(float) / sd
            smoothed = states[f"{shock}_smoothed"].to_numpy(float) / sd
            ax.axhline(0, color="#59636e", lw=.85)
            ax.fill_between(dates, 0, filtered, color=color, alpha=.11)
            ax.plot(dates, smoothed, color=color, ls="--", lw=1.1,
                    alpha=.65, label="Geglättet (Rückblick)")
            ax.plot(dates, filtered, color=color, lw=1.7,
                    label="Gefiltert (bis zum Quartal)")
            ax.scatter([dates[-1]], [filtered[-1]], s=30, color=color, zorder=5)
            ax.annotate(f"{filtered[-1]:+.1f}", (dates[-1], filtered[-1]),
                        xytext=(-7, 8), textcoords="offset points", ha="right",
                        fontsize=9, weight="bold", color=color)
            ax.set_title(f"{title} · {label}", loc="left", fontsize=12)
            ax.grid(axis="y", alpha=.22)
            if col == 0:
                ax.set_ylabel("Zustand / Innovations-SD")
            if row == 1:
                ax.xaxis.set_major_locator(mdates.YearLocator(4))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=2, frameon=False)
    fig.suptitle("Demand- und Supply-Zustände im Zeitverlauf · V4-Kandidat",
                 fontsize=15, weight="bold", y=.995)
    fig.text(.5, .025,
             f"Datenstichtag {as_of} · überwiegend revidierte Historie, keine strikten Echtzeit-Vintages. "
             "Die Linien sind latente Zustände, keine identifizierten Ereignisursachen oder Unsicherheitsbänder.",
             ha="center", fontsize=9, color="#4b5563")
    fig.tight_layout(rect=(0, .055, 1, .92), h_pad=2.0)
    savefig(fig, folder, "shock_history")


def create_v4_policy_rate_history(folder: Path, as_of: str, forecast_quarters: int = 3):
    """Show both observed policy-rate histories and the V4 structural mean path."""
    region_specs = (("EA", "EZB-Einlagezins", "#176b91"),
                    ("US", "Effektive Federal Funds Rate", "#c35b30"))
    series = {}
    for region, label, color in region_specs:
        historical = pd.read_csv(folder / region / "observations_quarter_end.csv")
        scenarios = pd.read_csv(folder / region / "scenario_forecast.csv")
        future = scenarios.loc[
            scenarios.variable.eq("rate") & scenarios.horizon.between(1, forecast_quarters),
            ["quarter", "horizon", "baseline"],
        ].sort_values("horizon")
        last_quarter = pd.Period(historical.quarter.iloc[-1], freq="Q")
        expected = [str(last_quarter + h) for h in range(1, forecast_quarters + 1)]
        if future.quarter.tolist() != expected or not np.isfinite(future.baseline).all():
            raise ValueError(f"Missing consecutive {region} structural rate forecasts")
        if not np.isfinite(historical.rate.to_numpy(float)).all():
            raise ValueError(f"Nonfinite {region} historical policy rates")
        series[region] = {
            "label": label, "color": color, "last_quarter": last_quarter,
            "history_dates": pd.PeriodIndex(historical.quarter, freq="Q").to_timestamp(how="end").normalize(),
            "history_values": historical.rate.to_numpy(float),
            "future_dates": pd.PeriodIndex(future.quarter, freq="Q").to_timestamp(how="end").normalize(),
            "future_values": future.baseline.to_numpy(float),
        }
    if series["EA"]["last_quarter"] != series["US"]["last_quarter"]:
        raise ValueError("EA and US policy-rate histories must end in the same quarter")

    last_date = series["EA"]["history_dates"][-1]
    future_end = series["EA"]["future_dates"][-1]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8), sharey=True)
    for ax, start in ((axes[0], pd.Timestamp("1999-01-01")),
                      (axes[1], pd.Timestamp("2018-01-01"))):
        ax.axvspan(last_date, future_end + pd.Timedelta(days=95),
                   color="#f1f4f7", zorder=0)
        ax.axvline(last_date, color="#687481", ls=":", lw=1)
        ax.axhline(0, color="#687481", lw=.8)
        for region, _, _ in region_specs:
            item = series[region]
            dates = item["history_dates"]
            values = item["history_values"]
            visible = dates >= start
            ax.plot(dates[visible], values[visible], color=item["color"], lw=1.8,
                    label=f"{item['label']} · beobachtet")
            projection_dates = pd.DatetimeIndex([last_date, *item["future_dates"]])
            projection_values = np.r_[values[-1], item["future_values"]]
            ax.plot(projection_dates, projection_values, color=item["color"],
                    lw=2.0, ls="--", marker="o", markersize=4.5,
                    label=f"{item['label']} · V4-Basispfad")
            if ax is axes[1]:
                ax.annotate(f"{projection_values[-1]:.2f} %",
                            (projection_dates[-1], projection_values[-1]),
                            xytext=(8, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=10,
                            weight="bold", color=item["color"])
        ax.set_xlim(start, future_end + pd.Timedelta(days=120))
        ax.set_ylabel("Zins (% p. a.)")
        ax.grid(axis="y", alpha=.22)
    axes[0].set_title("Gesamter Verlauf seit 1999", loc="left", fontsize=12)
    axes[1].set_title("Detail seit 2018 · nächste drei Quartale gestrichelt", loc="left", fontsize=12)
    axes[0].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].tick_params(axis="x", labelbottom=True)
    axes[1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(ncol=2, fontsize=9, frameon=False, loc="upper right")
    fig.suptitle("Leitzinsen von EZB und Fed mit V4-Modellprojektion",
                 fontsize=15, weight="bold", y=.99)
    fig.text(.5, .02,
             f"Datenstichtag {as_of}; letzte vollständige Beobachtung {series['EA']['last_quarter']}. "
             "EZB: Einlagezins am Quartalsende; Fed: effektiver Zins im letzten Quartalsmonat. "
             "Gestrichelt: bedingter Struktur-Basispfad, keine Eintrittswahrscheinlichkeit oder Unsicherheitsband.",
             ha="center", fontsize=8.5, color="#4b5563")
    fig.tight_layout(rect=(0, .055, 1, .95), h_pad=2)
    savefig(fig, folder, "policy_rate_history")


def create_report(root, config, snapshot):
    out = root / "outputs"
    model_out = out / config.get("output_version", "v2")
    model_out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((snapshot/"manifest.json").read_text())
    text = ["# Zinsmodell V3 für EZB und Fed – dateninformierte Demand- und Supply-Schocks", f"Datenstichtag: **{config['as_of']}**. Abruf: {manifest['retrieved_at']}. Rohdatenstand: `{snapshot.name}`.",
            "V3 behält genau einen persistenten aggregierten Demand Shock und einen persistenten aggregierten Supply Shock. Zwei getrennte dynamische Datenfaktoren erklären regularisiert einen Teil ihrer Innovationen; latente Reste bleiben bestehen. Ein nicht persistenter Policy-Rest verhindert, dass unerwartete Zinsentscheidungen einer der beiden Ursachen zugerechnet werden.",
            "## Daten und Interpretation", "Die Schätzung nutzt offizielle EZB-, Eurostat- und FRED-Reihen. Beim Euroraum wird die offizielle Reihe mit wechselnder Zusammensetzung (`geo=EA`) für HVPI und BIP verwendet, damit die Historie ab 1999 und der aktuelle Währungsraum abgedeckt werden. Gebietsänderungen können die Vergleichbarkeit beeinflussen. Der HVPI ist nicht saisonbereinigt; die Vorjahresmessung mildert saisonale Effekte.",
            "US-CPI Oktober 2025 fehlt in der offiziellen Reihe infolge des damaligen Government Shutdowns. Entsprechend bleibt die Quartalsinflation 2025Q4 unbeobachtet. Der Kalman-Filter nutzt dort nur die übrigen Messgrößen; der Wert wird nicht erfunden. Das Quartal bleibt als Prognoseursprung auf dem Zeitraster; fehlende Messungen bleiben im Filter unbeobachtet. [BLS-Erläuterung](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm).",
            "Die Outputlücke ist eine einseitig gefilterte statistische BIP-Abweichung, keine beobachtete oder theoretisch identifizierte natürliche Outputlücke. Ihre Trendparameter werden vorab festgelegt. Modellinterne Inflation und die entsprechenden CSV-Fehler verwenden logarithmische Prozentpunkte; Grafiken rechnen in gewöhnliche Inflationsprozente um.",
            "**Backtest: konservative Veröffentlichungsfristen, aber überwiegend heute revidierte Werte.** Kernmessungen werden vor der Outputlückenberechnung maskiert: 90 Tage für BIP/Preise, 31 Tage für US-Zinsaggregate. Ensemblegewichte nutzen nur bereits veröffentlichte Zielwerte (konservativ 31 Tage nach Zielquartalsende). Jeder Faktor wird am historischen Ursprung anhand seines angenommenen Veröffentlichungstags maskiert und vollständig neu standardisiert. Wo der Anbieter keine Vintages liefert, stammen ältere Werte trotzdem aus dem heutigen Datenstand. Das ist strenger als ein bloßes Abschneiden, aber noch kein vollständiger Echtzeit-Vintage-Test."]
    for region, title in [("EA", "EZB"), ("US", "Fed")]:
        folder = model_out/region
        fit = json.loads((folder/"fit.json").read_text())
        historical = pd.read_csv(folder/"historical_fit.csv")
        fc = pd.read_csv(folder/"forecast.csv")
        metrics = pd.read_csv(folder/"backtest"/"metrics.csv")
        params = pd.read_csv(folder/"parameters.csv")
        uncertainty = json.loads((folder/"uncertainty.json").read_text())
        shock_states = pd.read_csv(folder/"shock_states.csv")
        decomposition = pd.read_csv(folder/"shock_decomposition.csv")
        irf = pd.read_csv(folder/"impulse_responses.csv")
        fevd = pd.read_csv(folder/"variance_decomposition.csv")
        identification = json.loads((folder/"identification.json").read_text())
        factor_model = json.loads((folder/"factor_model.json").read_text())
        policy = pd.read_csv(folder/"policy_forecast.csv")
        idx = pd.PeriodIndex(historical.quarter, freq="Q").to_timestamp()
        fig, axes = plt.subplots(3, 1, figsize=(11,9), sharex=True)
        for ax, variable in zip(axes, LABELS):
            ax.plot(idx, display_values(historical[variable+"_observed"],variable), label="Beobachtet", color="#152d4a", lw=1.5)
            ax.plot(idx, display_values(historical[variable+"_filtered"],variable), label="Modell, gefiltert", color="#d5822b", lw=1.4)
            ax.set_ylabel(LABELS[variable]); ax.grid(alpha=.2)
        axes[0].set_title(f"{title}: historisches Matching (keine Prognosegüte)")
        axes[0].legend(); fig.tight_layout(); savefig(fig, folder, "historical_matching")
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        shock_dates = pd.PeriodIndex(shock_states.quarter, freq="Q").to_timestamp()
        for ax, shock in zip(axes, ["demand", "supply", "policy_residual"]):
            ax.plot(shock_dates, shock_states[shock+"_filtered"], label="Gefiltert", lw=1)
            ax.plot(shock_dates, shock_states[shock+"_smoothed"], label="Geglättet", lw=1.4)
            ax.axhline(0, color="gray", lw=.7); ax.grid(alpha=.2); ax.set_ylabel(shock)
        axes[0].legend(); axes[0].set_title(f"{title}: latente Schockzustände")
        fig.tight_layout(); savefig(fig, folder, "shock_states")
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        colors = {"demand":"#d5822b", "supply":"#b64b3a", "policy_residual":"#2376a8"}
        for ax, variable in zip(axes, LABELS):
            for shock in colors:
                d = irf[(irf.variable==variable) & (irf.shock==shock)]
                ax.plot(d.horizon, display_values(d.response, variable), label=shock,
                        color=colors[shock])
            ax.axhline(0, color="gray", lw=.7); ax.grid(alpha=.2); ax.set_ylabel(LABELS[variable])
        axes[0].legend(); axes[0].set_title(f"{title}: Reaktion auf einen 1-SD-Impuls")
        axes[-1].set_xlabel("Quartale nach Impuls")
        fig.tight_layout(); savefig(fig, folder, "impulse_responses")
        fig, axes = plt.subplots(3, 1, figsize=(11,9))
        for ax, variable in zip(axes, LABELS):
            f = fc[fc.variable == variable]
            dates = pd.PeriodIndex(f.quarter, freq="Q").to_timestamp()
            for cov, alpha in [(95,.10),(80,.16),(50,.23)]:
                ax.fill_between(dates, display_values(f[f"lower_{cov}"],variable), display_values(f[f"upper_{cov}"],variable), color="#2376a8", alpha=alpha, label=f"{cov}%-Band")
            ax.plot(idx[-8:], display_values(historical[variable+"_observed"].tail(8),variable), color="#152d4a", label="Beobachtet")
            ax.plot(dates, display_values(f.baseline,variable), color="#126da0", label="Basispfad", lw=2)
            ax.plot(dates, display_values(f.demand_plus_1sd,variable), "--", color="#d5822b", label="Demand +1 SD")
            ax.plot(dates, display_values(f.supply_plus_1sd,variable), "--", color="#b64b3a", label="Supply +1 SD")
            ax.set_ylabel(LABELS[variable]); ax.grid(alpha=.2)
            ax.axvline(idx[-1], color="gray", ls=":")
            ticks = pd.PeriodIndex(f.quarter, freq="Q")[::2]
            ax.set_xticks(ticks.to_timestamp(),ticks.astype(str))
        axes[0].set_title(f"{title}: bedingter Ausblick ab {fit['end']} | Datenstand {config['as_of']}")
        axes[0].legend(ncol=4, fontsize=8); fig.tight_layout(); savefig(fig, folder, "forecast")
        f_rate = fc[fc.variable=="rate"]
        rate_metrics = metrics[(metrics.variable=="rate") & (metrics.phase=="all")]
        fig, ax = plt.subplots(figsize=(8,4.5))
        horizons = sorted(rate_metrics.horizon.unique())
        models = [m for m in ["NK", "V2", "market_curve", "AR1", "constant"]
                  if m in set(rate_metrics.model)]
        width = .8 / max(len(models), 1)
        for i, model in enumerate(models):
            m = rate_metrics[rate_metrics.model==model].sort_values("horizon")
            ax.bar(np.arange(len(m))+(i-(len(models)-1)/2)*width,
                   m.rmse, width=width, label=model)
        ax.set_xticks(np.arange(len(horizons)), [f"{h} Quartal" if h == 1 else f"{h} Quartale" for h in horizons])
        ax.set_ylabel("Zins-RMSE (Prozentpunkte)"); ax.set_title(f"{title}: historische Prognosefehler ab 2015")
        ax.legend(); ax.grid(axis="y",alpha=.2); fig.tight_layout(); savefig(fig, folder, "backtest_errors")
        rate_obs = historical.rate_observed.iloc[-1]
        lag_days = (pd.Timestamp(config["as_of"])-pd.Period(fit["end"],freq="Q").end_time.normalize()).days
        residual_size = decomposition.groupby("variable")[["policy_residual", "measurement_residual"]].agg(
            lambda x: np.sqrt(np.nanmean(np.asarray(x)**2))).reset_index()
        text += [f"## {title}", f"Schätzstichprobe: **{fit['start']} bis {fit['end']}**, {fit['nobs']} Quartale. Abstand vom Quartalsende zum Datenstichtag: {lag_days} Tage. Letzter beobachteter Quartalszins: **{rate_obs:.2f}%**. Aktuellere Monatswerte stehen in `latest_observations.csv`; sie sind nicht in den Prognosestart hineingemischt.",
                 f"Optimierer konvergiert: **{'ja' if fit['converged'] else 'nein'}**. Größter Gleichungsrest: {fit['equation_residual']:.2e}. Größter stabiler Eigenwertbetrag: {fit['max_stable_root']:.4f}.",
                 f"Freigabestatus: **{identification['release_status']}**. " + ("; ".join(identification['release_reasons']) if identification['release_reasons'] else "Alle automatischen Freigabekriterien erfüllt."),
                 "### Aktuelle Schockeinschätzung", table_md(shock_states.tail(1)),
                 "### Datenbrücke", table_md(pd.DataFrame([
                     {"Block": block, "Koeffizient": values["coefficient"],
                      "Innovation-Korrelation": values["innovation_correlation"],
                      "erklärter Varianzanteil": values["explained_variance_share"]}
                     for block, values in factor_model["bridge"].items()])),
                 "### Größe der nicht zugeordneten Reste (RMS)", table_md(residual_size),
                 "### Bedingter Zinspfad", table_md(f_rate[["quarter", "baseline", "lower_80", "upper_80", "demand_plus_1sd", "supply_plus_1sd"]].rename(columns={"quarter":"Quartal","baseline":"Basis %","lower_80":"80% unten","upper_80":"80% oben","demand_plus_1sd":"Demand +1 SD","supply_plus_1sd":"Supply +1 SD"})),
                 "### Separater Marktbenchmark und validiertes Ensemble", table_md(policy),
                 "### Historische Zinsprognosefehler", table_md(rate_metrics[["model","horizon","n","mae","rmse"]])]
        nk = rate_metrics[rate_metrics.model=="NK"].set_index("horizon")
        cn = rate_metrics[rate_metrics.model=="constant"].set_index("horizon")
        wins = [str(h) for h in nk.index if nk.loc[h,"rmse"] < cn.loc[h,"rmse"]]
        text += [f"Gegenüber einem unveränderten Zins hat das NK-Modell bei folgenden Horizonten den niedrigeren RMSE: **{', '.join(wins) if wins else 'keinem'}** (Quartale). Ein guter historischer Kurvenfit ist daher nicht mit überlegener Prognoseleistung gleichzusetzen."]
        bt_fits = json.loads((folder/"backtest"/"fits.json").read_text())
        text += [f"Backtest-Schätzungen: {len(bt_fits)}, davon {sum(not f['converged'] for f in bt_fits)} ohne bestätigte Optimiererkonvergenz. Detaillierte Fehler für die Zeit ab 2021, die Pandemie und Niedrigzinsphasen: `backtest/metrics.csv`.",
                 "### Parameterschätzung und Grenzen", table_md(params[["parameter","estimate","lower_bound","upper_bound"]]),
                 "Hinweise aus der Schätzung: " + ("; ".join(fit["warnings"]) if fit["warnings"] else "Keine automatischen Grenzwertwarnungen."),
                 f"Die MCMC-Auswertung nutzt {uncertainty['accepted']} Parametersätze und insgesamt {config['parameter_draws']*config['paths_per_draw']} Simulationspfade. Maximales Split-R-hat: {uncertainty['max_rhat']:.3f}; kleinste geschätzte effektive Stichprobengröße: {uncertainty['min_ess']:.0f}; mittlere Metropolis-Akzeptanz: {uncertainty['acceptance_rate']:.1%}. " + " ".join(uncertainty['warnings']),
                 "### Identifikation und Varianzbeiträge",
                 f"Synthetische Zustandswiedergewinnung – Demand-Korrelation: **{identification['synthetic_shock_recovery']['demand']['correlation']:.3f}**, Supply-Korrelation: **{identification['synthetic_shock_recovery']['supply']['correlation']:.3f}**. Größte absolute posteriori Korrelation zwischen Demand- und Supply-Parametern: **{identification['max_abs_demand_supply_parameter_correlation']:.3f}**.",
                 table_md(fevd[(fevd.variable=="rate") & fevd.horizon.isin([1,2,4,8])][["horizon","component","share"]]),
                 f"![Matching {title}]({region}/historical_matching.png)",
                 f"![Schockzustände {title}]({region}/shock_states.png)",
                 f"![Impulsantworten {title}]({region}/impulse_responses.png)",
                 f"![Zinsausblick {title}]({region}/forecast.png)", f"![Backtest {title}]({region}/backtest_errors.png)"]
        old = rate_metrics[rate_metrics.model=="V2"]
        new = rate_metrics[rate_metrics.model=="NK"]
        comparison = new.merge(old, on="horizon", suffixes=("_V3", "_V2"))
        if len(comparison):
            comparison = comparison[["horizon", "mae_V2", "mae_V3",
                                     "rmse_V2", "rmse_V3"]]
            improvements = comparison.loc[
                comparison.rmse_V3 < comparison.rmse_V2, "horizon"].astype(str).tolist()
            text += [
                "### Vergleich mit V2 im identischen Backtest",
                table_md(comparison),
                "Die Datenbrücke verbessert den Zins-RMSE gegenüber V2 bei " +
                (f"**{', '.join(improvements)} Quartal(en)**."
                 if improvements else "**keinem ausgewerteten Horizont**.") +
                " Das Ergebnis wird ohne nachträgliche Erweiterung des Modells ausgewiesen.",
            ]
        if (folder/"sensitivity.csv").exists():
            sens = pd.read_csv(folder/"sensitivity.csv")
            text += ["### Robustheit", table_md(sens[["variant","converged","rate_h2","rate_h4","rate_h8","objective"]]), "Zielfunktionswerte unterschiedlicher Daten-/Regularisierungsvarianten sind nicht unmittelbar vergleichbar; entscheidend ist die Änderung der Zinswege."]
    text += ["## Was die Bänder und Szenarien aussagen", "Die 50-/80-/95-Prozent-Bänder enthalten zukünftige strukturelle Schocks, die Unsicherheit des letzten gefilterten Zustands und MCMC-Ziehungen der Parameter aus einer Dichte proportional zur exponentierten regularisierten Log-Likelihood. Parametergrenzen und Stabilität werden eingehalten. Die Vorschlagsverteilung wird nur während der Aufwärmphase angepasst. Die Referenzdichte ist flach in den dokumentierten logarithmischen/linearen Schätzkoordinaten; die Regularisierung wirkt als zusätzliche Priorinformation. Es handelt sich um modellbedingte, approximative Verteilungen, nicht um empirisch nachgewiesene Abdeckungswahrscheinlichkeiten. Unzureichende MCMC-Durchmischung wird oben ausdrücklich ausgewiesen. Der Basispfad verwendet den geschätzten Modus; der simulierte Median kann davon abweichen.",
             "Die dargestellten Bänder beziehen sich auf latente Modellgrößen. Zusätzlich enthalten die CSV-Dateien mit `observed_` bezeichnete Intervalle einschließlich Messfehlern. Demand- und Supply-Szenarien setzen einmalig im ersten Prognosequartal Impulse von einer geschätzten Standardabweichung. Ihnen werden keine Eintrittswahrscheinlichkeiten zugeordnet.",
             "Die Modellstruktur, Trendwahl, geldpolitische Regimewechsel und Datenrevisionen sind nicht vollständig in diesen Bändern erfasst. Das Modell besitzt keine effektive Zinsuntergrenze und keinen expliziten QE-Kanal. Externe Faktoren informieren aggregierte Schocks, identifizieren aber weiterhin kein einzelnes geopolitisches Ereignis.",
             "## Quellen und Reproduktion", "[ECB Data Portal einschließlich CISS, BLS, SPF und Wage Tracker](https://data.ecb.europa.eu/) · [Eurostat-API](https://ec.europa.eu/eurostat/web/user-guides/data-browser/api-data-access/api-introduction) · [FRED](https://fred.stlouisfed.org/) · [Philadelphia Fed SPF](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/survey-of-professional-forecasters) · [Atlanta Fed Wage Growth Tracker](https://www.atlantafed.org/chcs/wage-growth-tracker) · [Dallas Fed Global Real Activity/IGREA](https://fred.stlouisfed.org/series/IGREA) · [EIA-Rohöldaten](https://www.eia.gov/dnav/pet/pet_sum_sndw_dcus_nus_w.htm) · [NY Fed GSCPI](https://www.newyorkfed.org/research/policy/gscpi) · [QZ-Dokumentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.ordqz.html) · [statsmodels-Zustandsraummodelle](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_custom_models.html). Exakte API-URLs, Datenstände und Prüfsummen: `data/raw/<Snapshot>/manifest.json`. Modellgrundlage: bereitgestellte Bachelorarbeit, Kapitel 5.6 und Tabelle 2.",
             "Ausführung und mathematische Konventionen sind in `README.md` und `METHODIK.md` dokumentiert. Alle Grafiken liegen zusätzlich als PDF vor."]
    (model_out/"ERGEBNISSE.md").write_text("\n\n".join(text), encoding="utf-8")
