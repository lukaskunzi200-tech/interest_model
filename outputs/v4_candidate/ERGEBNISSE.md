# Zinsmodell V4 – Kandidatenstatus

V4 nutzt Release-Innovationen, zwei theoriegebundene Faktoren und eine gemeinsame Schätzung der Faktorbrücken mit dem NK-Kern. Der Bericht trennt implementierte Funktionen von offenen Freigabekriterien.

## Implementierter Kern

- Primärziel: Leitzins am Quartalsende; Quartalsdurchschnitt bleibt als V3-Vergleich erhalten.
- Expanding AR(2) plus verzögertes Blocksignal erzeugt News ohne aktuelle oder zukünftige Releases.
- Student-t-Robustifizierung mit sieben Freiheitsgraden; ungekappte News bleiben rekonstruierbar.
- EBP/CISS erhalten doppeltes vorab festgelegtes Gewicht; VIX bleibt außerhalb der Schockfaktoren.
- Demand- und Supply-Brücken werden zusammen mit den NK-Parametern geschätzt.
- Direkte Bayesian-Ridge-Prognosen werden separat für 1, 2, 4 und 8 Quartale erzeugt.
- Ensemblegewichte sind nichtnegativ, summieren sich auf eins und stammen ausschließlich aus abgeschlossenen früheren Backtestursprüngen.

## EA

Verfügbare bzw. konstruierte Reihen: **15/22**.
Strikter Vintage-Status: **nicht erfüllt**.

Gemeinsam geschätzte Brücke: `lambda_D=0.0018`, `lambda_S=0.0243`. Optimizer: **konvergiert**.

Stärkste Demand-Ladungen: `ea_ciss` 0.79, `ea_loan_demand` 0.09, `ea_industrial_production` 0.08, `ea_retail` 0.06, `ea_credit_standards` -0.01.

Stärkste Supply-Ladungen: `ea_ppi_energy` 0.72, `ea_ppi_intermediate` 0.65, `food_prices` 0.46, `ea_gas` 0.34, `gscpi` 0.25.

Ölmodul: **nicht in den Faktoren**. Oil VAR sign restrictions admitted too few rotations Die auf drei Monate verschärfte Vorzeichenrestriktion wird nicht auf eine Impact-only-Lösung zurückgesetzt.

Aktuelle Zinspfade (Prozent p.a.):

| Horizont | Struktur | Direct Ridge | Markt-Fallback | Ensemble |
|---:|---:|---:|---:|---:|
| 1Q | 2.31 | 2.07 | 2.52 | 2.28 |
| 2Q | 2.37 | 1.97 | 2.72 | 2.39 |
| 4Q | 2.42 | 1.56 | 2.95 | 2.63 |
| 8Q | 2.40 | 2.19 | 3.13 | 2.40 |

## US

Verfügbare bzw. konstruierte Reihen: **19/25**.
Strikter Vintage-Status: **nicht erfüllt**.

Gemeinsam geschätzte Brücke: `lambda_D=0.0739`, `lambda_S=0.0197`. Optimizer: **konvergiert**.

Stärkste Demand-Ladungen: `us_real_consumption` 0.91, `us_retail` 0.81, `us_payrolls` 0.80, `us_initial_claims` 0.77, `us_ebp` 0.75.

Stärkste Supply-Ladungen: `gscpi` 1.03, `food_prices` 0.39.

Ölmodul: **nicht in den Faktoren**. Oil VAR sign restrictions admitted too few rotations Die auf drei Monate verschärfte Vorzeichenrestriktion wird nicht auf eine Impact-only-Lösung zurückgesetzt.

Aktuelle Zinspfade (Prozent p.a.):

| Horizont | Struktur | Direct Ridge | Markt-Fallback | Ensemble |
|---:|---:|---:|---:|---:|
| 1Q | 3.65 | 3.34 | 4.07 | 4.02 |
| 2Q | 3.66 | 3.38 | 4.12 | 4.06 |
| 4Q | 3.63 | 3.43 | 4.35 | 4.10 |
| 8Q | 3.46 | 3.74 | 4.63 | 3.72 |

## Historischer Demand-/Supply-Verlauf

Die Kurven zeigen latente Zustände geteilt durch die geschätzte Standardabweichung der Quartalsinnovation. Durchgezogen: gefiltert mit Daten bis zum jeweiligen Quartal; gestrichelt: mit späteren Daten rückblickend geglättet. Die Historie enthält überwiegend heute revidierte Werte.

![Demand- und Supply-Zustände im Zeitverlauf](shock_history.png)

[Grafik als PDF](shock_history.pdf)

## Leitzinsverlauf und nächste drei Quartale

Durchgezogen sind die beobachteten Quartalsendwerte: EZB-Einlagezins und effektive Federal Funds Rate des letzten Quartalsmonats. Gestrichelt ist der bedingte strukturelle V4-Basispfad für drei Quartale. Er ist weder ein Ensemblepfad noch eine Zusage der Zentralbank.

![Historische Leitzinsen und V4-Projektion](policy_rate_history.png)

[Zinsgrafik als PDF](policy_rate_history.pdf)

## Freigabe

Status: **candidate**.

- Strikte Provider-Vintages sind unvollständig.
- Posterior-Mediane mit integrierter Faktorunsicherheit fehlen.
- Der getrennte verzögerte Supply-Passthrough-Zustand fehlt.
- Der langsame r*-Zustand ist noch nicht in den strukturellen Zustandsraum integriert.
- Die zensierte Messgleichung an der effektiven Zinsuntergrenze fehlt.
- Die gemeinsame hierarchische EA-/US-Posterior-Schätzung fehlt.
- OIS/Futures- und Policy-Survey-Adapter fehlen.
- Die Drei-Monats-Vorzeichenrestriktionen des Ölmoduls scheitern mit dem verfügbaren Mengenproxy.
- Mindestens eine Schätzung liegt an einer Parametergrenze oder ist nicht konvergiert.
- Mindestens ein Indikatorblock verfehlt Stabilitäts- oder Verbesserungsgrenze.
- EA ensemble lacks complete finite metrics or does not beat every best standalone primary horizon by 3%
- US ensemble lacks complete finite metrics or does not beat every best standalone primary horizon by 3%
- EA horizon 1 empirical density coverage is materially miscalibrated
- EA horizon 2 empirical density coverage is materially miscalibrated
- EA horizon 4 empirical density coverage is materially miscalibrated
- US horizon 1 empirical density coverage is materially miscalibrated
- US horizon 2 empirical density coverage is materially miscalibrated
- US horizon 4 empirical density coverage is materially miscalibrated

Solange ein Punkt offen ist, bleiben sämtliche Dateien unter `outputs/v4_candidate`; V3 bleibt der Strukturbenchmark.

## Vollständiger Pseudo-Echtzeit-Backtest

Die Kernvariablen verwenden konservative Veröffentlichungsfristen (90 Tage für BIP/Preise, 31 Tage für US-Zinsaggregate); Faktoren verwenden ihre Release-Masken. Ensemblegewichte nutzen nur bereits veröffentlichte Zielwerte. Die Historien sind überwiegend heute revidiert. RMSE des Endquartalszinses:

| Region | Horizont | Bestes Modell | RMSE | V4 Struktur | Markt-Fallback |
|---|---:|---|---:|---:|---:|
| EA | 1Q | structural | 0.296 | 0.296 | 0.418 |
| EA | 2Q | structural | 0.568 | 0.568 | 0.601 |
| EA | 4Q | structural | 1.008 | 1.008 | 1.035 |
| US | 1Q | market | 0.288 | 1.057 | 0.288 |
| US | 2Q | market | 0.539 | 1.303 | 0.539 |
| US | 4Q | market | 1.144 | 1.530 | 1.144 |

Der Backtest wählt kein Modell nachträglich aus; die Tabelle dokumentiert, dass ein gemeinsamer Gewinner für beide Regionen derzeit fehlt.

