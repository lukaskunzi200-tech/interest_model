# Modell, Messung und Validierung

## V4-Kandidat: Release-News und Freigabelogik

V4 verarbeitet jede produktive Konjunkturreihe zuerst als `released - forecast_before_release`. Die Prognose besteht aus einem kleinen expandierenden AR(2) und dem um eine Veröffentlichung verzögerten Blocksignal. Quartalsreihen verwenden ihre vorherigen tatsächlichen Veröffentlichungen als Lags und werden zwischen Releases nicht vorwärtsgefüllt. Ein Student-t-Score mit sieben Freiheitsgraden begrenzt den Einfluss extremer Releases; die ungekappte Überraschung bleibt separat rekonstruierbar.

EBP beziehungsweise CISS erhalten in der Faktorschätzung ein vorab festgelegtes Gewicht von zwei, VIX bleibt Diagnostik. Demand und Supply besitzen keine Kreuzladungen. Anders als in V3 werden die beiden nichtnegativen Brückenladungen innerhalb derselben regularisierten Likelihood wie die NK-Parameter geschätzt. Der aktuelle Kandidatenlauf berichtet dennoch einen gemeinsamen Modus: vollständige Posterior-Mediane, Faktorunsicherheit, strikte Provider-Vintages, OIS/Futures- und Survey-Adapter sowie verschachtelte Dichtebacktests sind Freigabekriterien und werden nicht durch Ersatzannahmen als erfüllt markiert.

Das primäre Zinsziel ist der letzte verfügbare Leitzinswert eines abgeschlossenen Quartals. Der Quartalsdurchschnitt bleibt sekundär. Ein direkter Bayesian-Ridge-Challenger wird je Horizont separat geschätzt. Ein Ensemblewert entsteht ausschließlich, wenn nichtnegative, auf eins summierende Gewichte aus früheren historischen Ursprüngen übergeben werden.

## 1. Struktureller V2-Kern und V3-Datenbrücke

Grundlage bleiben IS-Kurve, hybride Phillips-Kurve und geglättete Taylor-Regel der Bachelorarbeit. V2 ersetzt den persistenten Geldpolitikschock durch einen aggregierten Demand Shock und behält einen nicht persistenten Policy-Rest. Ein adverser Supply Shock bildet gleichzeitig kurzfristig geringere Kapazität und höheren Kostendruck ab:

```text
x[t]  = E[x[t+1]] − (i[t] − E[π[t+1]]) / σ + d[t] − 1.5 s[t]
π[t]  = (1−γb) E[π[t+1]] + γb π[t−1] + κ x[t] + 0.03 s[t]
i[t]  = ρi i[t−1] + (1−ρi) (φπ π[t] + φx x[t]) + v[t]
d[t]  = ρd d[t−1] + εd[t]
s[t]  = ρs s[t−1] + εs[t]
v[t]  = εv[t]
```

Die relative Supply-Normalisierung ist vorab fixiert: Eine Einheit reduziert die kurzfristige Aktivität direkt um 1,5 Outputlückenpunkte und erzeugt 0,03 quartalsweisen Inflationspunkt Kostendruck. Die geschätzte Standardabweichung bestimmt die empirische Größe. Diese feste Relation verhindert einen zusätzlichen schwach identifizierten Parameter; zusätzlich werden nur Parametersetzungen zugelassen, deren Impulsantwort die definierenden Demand-, Supply- und Policy-Vorzeichen erfüllt.

Nur d und s sind persistente, interpretierte Makroschocks. v ist ein i.i.d. Policy-Rest, damit unerwartete Zinsentscheidungen nicht als Nachfrage oder Angebot etikettiert werden. Alle Innovationen sind gegenseitig unkorreliert. V3 ergänzt bedingte Innovationsmittel, ohne einen dritten Makroschock einzuführen:

```text
d[t] = ρd d[t−1] + λD FD[t] + ηd[t]
s[t] = ρs s[t−1] + λS FS[t] + ηs[t]
```

FD und FS werden getrennt als je ein EM-PCA-Faktor mit anschließendem AR(1)-Kalman-Filter geschätzt. Jede Reihe ist vorab genau einem Block zugewiesen; Kreuzladungen werden nicht zugelassen. Die beiden nichtnegativen Brückenkoeffizienten entstehen aus einer Ridge-Regression auf die gefilterten V2-Schockinnovationen und werden so gedeckelt, dass der Faktor höchstens 70 Prozent ihrer Standardabweichung erklärt. ηd und ηs bleiben deshalb erhalten.

Der Ölpreis geht nicht roh in FS ein. Ein kleines monatliches VAR aus CPI-deflationiertem Brentpreis, EIA-Produktion, dem Dallas-Fed-Index globaler Realaktivität und Lagerbeständen verwendet zufällige orthogonale Rotationen. Eine globale Nachfragekomponente muss Preis, Produktion und Aktivität auf Impact erhöhen; ein adverser Angebotsschock muss den Preis erhöhen und Produktion sowie Aktivität senken. Die medianen akzeptierten strukturellen Innovationen gehen getrennt in Demand und Supply ein. Die frei und zeitnah verfügbare EIA-Mengenreihe misst US-Produktion statt vollständiger Weltproduktion; das Modul ist daher eine transparente Proxy-Identifikation und kein vollständiger Nachbau des Kilian-SVAR.

Die Originalwerte aus Tabelle 2 stehen in `model.THESIS`. Insbesondere κ, Reaktionskoeffizienten, Glättung und Inflationsgewichte dienen als Referenz. β=0,99 wird dokumentiert, taucht aber in der finalen hybriden Spezifikation der Thesis mit γf+γb=1 nicht separat auf. σ bleibt zunächst 1; Sensitivitätsläufe verwenden 0,5 und 2. Die Prognoseversion verwendet durchgängig Quartale. Die ursprüngliche nachträgliche Interpretation einer Periode als zwei Monate wird nicht übernommen.

Die Thesis-Schockgrößen 0,028/0,045 sind in Dezimaleinheiten und unter der dortigen Periodenkonvention angegeben. Sie werden als Referenz dokumentiert, **nicht** unverändert als quartalsweise Standardabweichung eingesetzt. Demand-, Supply- und Policy-Rest-Standardabweichungen werden aus Daten geschätzt.

## 2. Rationale Erwartungen und Einheiten

Für z=(x,π,i,d,s,v,π[-1],i[-1]) wird A E[z[t+1]]=B z[t] gebildet. Eine geordnete QZ-Zerlegung des Paares (B,A) trennt die stabilen Eigenwerte. Es müssen genau fünf stabile Eigenwerte vorliegen: Demand, Supply, der Nullwurzel-Policy-Rest und zwei Verzögerungen. Die Projektion des stabilen Unterraums auf (d,s,v,π[-1],i[-1]) muss invertierbar sein. Andernfalls wird die Parametersetzung verworfen. Ein unendlicher Eigenwert entspricht der statischen Taylor-Gleichung. Anschließend wird A·Policy·Transition−B·Policy numerisch geprüft.

Zustandsraum: w=(d,s,v,π[-1],i[-1],π[-2],π[-3]). Die ersten drei Zustände erhalten orthogonale Innovationen; v besitzt keine Persistenz. Modellzinsen und Inflation sind **quartalsweise Prozentpunkte**, x logarithmische Prozentpunkte. Die IS-Gleichung bezieht sich auf Abweichungen: Der implizite konstante natürliche Realzins beträgt i*/4−100·log(1,02)/4. Langfristige Produktivität bleibt im einseitigen Outputtrend und wird nicht als zusätzlicher stochastischer Schock geschätzt.

```text
Zins_beobachtet[t]     = i* + 4 i[t] + Messfehler_Zins[t]
Inflation_log_yoy[t]   = 100 log(1,02) + π[t]+π[t−1]+π[t−2]+π[t−3]
                         + Messfehler_Inflation[t]
Outputlückenproxy[t]   = x[t] + Messfehler_Output[t]
```

Die Inflationsreihe ist die Vorjahresdifferenz des quartalsweisen **Mittels der logarithmierten Monatsindizes**. Dadurch ist die Summe der vier Quartalsinflationen exakt die gemessene logarithmische Jahresinflation. Ein konstanter π-Gleichgewichtswert von 100·log(1,02)/4 entspricht exakt 2% pro Jahr. Beim nominalen Zins wird die übliche einfache Annualisierung genutzt. φx bezieht sich auf die quartalsweisen Modellgrößen; eine direkt auf Jahreszinsen geschätzte Taylor-Regel hätte entsprechend andere Koeffizienteneinheiten.

## 3. Daten und Outputlücke

US-Reihen: FEDFUNDS, CPIAUCSL, GDPC1; PCEPI als Robustheit. Der US-Quartalszins ist das gleichgewichtete Mittel der drei veröffentlichten Monatsdurchschnitte der effektiven Federal Funds Rate. EZB: FM.B.U2.EUR.4F.KR.DFR.LEV, auf Kalendertage fortgeschriebene gültige Zinssätze und daraus Quartalsmittel. Eurostat: `prc_hicp_minr`, TOTAL, I25, geo=EA; `namq_10_gdp`, B1GQ, CLV20_MEUR, SCA, geo=EA. Der aktuelle HVPI-Nachfolgedatensatz verwendet `coicop18` statt `coicop`.

Nur vollständige Dreimonatsgruppen ergeben Quartalsmittel. Nur abgeschlossene Kalenderquartale und vollständig beobachtete Randperioden bestimmen den Prognosestart. Interne Datenlücken bleiben als NaN erhalten, damit der Kalman-Filter die jeweilige Messung auslässt, ohne Zeit zu komprimieren. Das betrifft die US-Inflation 2025Q4 infolge des fehlenden Oktober-CPI. Forecasts für eine künftig fehlende tatsächliche Messung werden im Backtest nicht bewertet.

Outputtrend: 100·log(BIP) = lokales Niveau + transitorische Abweichung; Niveau[t]=Niveau[t−1]+Steigung[t−1]+ηL[t], Steigung[t]=Steigung[t−1]+ηS[t]. Standardabweichungen laut Konfiguration: transitorisch 2, Niveau 0,05, Steigung 0,05. Initialisierung am ersten BIP-Wert (1995), Steigung 0, Varianzen (100,4). Es wird ausschließlich gefiltert, niemals mit späteren Werten geglättet. Das Training beginnt nach dieser Vorlaufphase 1999. Die festen Trendhyperparameter werden nicht auf der späteren Testperiode optimiert. Der Näherungswert ist nicht mit der modelltheoretischen natürlichen Outputlücke identisch.

### Externe Faktorblöcke

Supply umfasst den identifizierten Öl-Angebotsschock, GSCPI, Weltmarkt-Nahrungsmittelpreise und im Euroraum Gas sowie Energie- und Vorleistungsgüter-PPI. Demand umfasst Konsum beziehungsweise Einzelhandel, Industrieproduktion, Arbeitsmarktknappheit, Kreditnachfrage, umgekehrt orientierte Kreditstandards und Finanzstress. Für die USA kommen ANFCI und Excess Bond Premium hinzu, für den Euroraum CISS und ECB Bank Lending Survey. VIX, Inflation Compensation, ECB/Philadelphia-Fed-SPF-Wachstum und die ECB/Atlanta-Fed-Wage-Tracker bleiben reine Kontrollen. Staatsanleiherenditen bei 3, 6, 12 und 24 Monaten bilden ausschließlich einen Marktbenchmark; sie verändern weder historische Schocks noch die Taylor-Regel.

Tägliche und wöchentliche Reihen werden je Monat gemittelt, Renditen am Monatsende genommen. Transformationen sind im Registry-Eintrag festgelegt: Level, Differenz oder annualisierte logarithmische Drei-Monats-Änderung. Vor der Faktorbildung werden Reihen kausal am angenommenen Veröffentlichungstag maskiert. Fehlende Randwerte bleiben fehlend und werden im Zustandsfilter verarbeitet; es gibt keine Vorwärtsfüllung künftiger Veröffentlichungen. Mittelwerte, Skalen, Ladungen und Brücken werden bei jedem Backtestursprung neu geschätzt.

Jeder Abruf erzeugt unveränderte Rohdateien, geparste Reihen, SHA-256-Prüfsummen und ein gemeinsames Manifest. Der aktuelle Datenstand ist `archived-current-values-with-release-lags`: Der historische Informationsumfang wird anhand des Release-Kalenders rekonstruiert, doch ältere Werte sind bei Quellen ohne Vintage-API die beim heutigen Abruf gelieferten Revisionen. Neue Abrufe werden als neue unveränderliche Snapshots gespeichert.

## 4. Schätzung und Parameterunsicherheit

Stationär initialisierter Kalman-Filter in einem eigenen `statsmodels.MLEModel`. Zielfunktion: negative Log-Likelihood plus ½ Summe quadrierter regularisierter Parameterabweichungen. Grenzen und Startwerte stehen in `model.py`, endgültige Werte in `parameters.csv`. L-BFGS-B verwendet mehrere Startpunkte; ungültige RE-Lösungen erhalten keine endliche zulässige Likelihood. Der beste gefundene Wert ist keine Garantie für ein globales Maximum.

Die Taylor-Reaktionen sind mit φπ=2 und φx=1 kalibriert. Sie werden mit nur drei Messreihen nicht zusätzlich geschätzt. Logarithmische Schätzkoordinaten gelten für κ, alle drei Innovations- und alle Messfehlerstandardabweichungen. Übrige Parameter werden linear in ein Einheitsintervall abgebildet. Die Regularisierung verwendet folgende Zentren/Skalen: log(κ/κ_Thesis)/1,2; (ρi−ρi_Thesis)/0,25; (γb−γb_Thesis)/0,25; (ρd−0,5)/0,35; (ρs−ρs_Thesis)/0,35; log(sd_d/0,3)/1,2; log(sd_s/0,3)/1,2; log(sd_policy/0,05)/0,6; (i*−3)/2; für Messfehler log(sd/Referenz)/0,7 mit Referenzen (0,1;0,25;0,5).

Unabhängige positive Messfehler trennen beobachtungsspezifische Abweichungen von den gemeinsamen strukturellen Zuständen. Große Standardabweichungen werden als begrenzter struktureller Fit gemeldet. Ihre oberen Grenzen betragen 0,5 Prozentpunkte für den Zins, 1 für logarithmische Inflation und 2 für die Outputlücke.

Da die empirischen Optima an Parametergrenzen liegen und die volle Hesse-Matrix dort nicht positiv sein muss, wird die Parameterunsicherheit **direkt per Metropolis-MCMC** bestimmt. Ziel ist exp(−Zielfunktion) bezüglich der dokumentierten Schätzkoordinaten auf dem zulässigen Einheitswürfel. Das entspricht einer regularisierten Quasi-Posterior-Verteilung mit expliziter Referenzdichte, nicht rein frequentistischen Konfidenzintervallen. Mischung aus symmetrischen reflektierten Einzelparameterbewegungen und multivariaten Normalvorschlägen mit Verwerfung außerhalb der Grenzen. Anpassung von Schrittweiten/Kovarianz nur im Warm-up, anschließend eingefroren. Seeds, Ketten, Akzeptanz, Split-R-hat und approximative ESS werden gespeichert. Bei R-hat>1,01 oder ESS<400 sind die Bänder ausdrücklich vorläufig.

Für jeden gezogenen Parametersatz wird der historische Datensatz erneut gefiltert. Der letzte Zustand wird aus seiner bedingten Normalverteilung gezogen; zukünftige strukturelle Schocks werden anschließend simuliert. Latente Bänder und zusätzlich um Messfehler erweiterte Beobachtungsbänder werden getrennt gespeichert. Unsicherheit über Datenrevisionen, Trendhyperparameter und alternative Modellstrukturen ist nicht vollständig enthalten. Robustheitsläufe ergänzen diese Sicht.

## 5. Validierung

Expandierende Trainingsfenster, Ursprünge ab 2015Q1, primäre Horizonte 1/2/4 Quartale und ergänzend 8 Quartale. Daten, Trend, Faktorstandardisierung, Ladungen und Brücken werden an jedem Ursprung neu geschätzt; Warmstarts stammen ausschließlich aus der vorherigen historischen Schätzung. Für alle Modelle gelten dieselben Ursprünge/Zielwerte. Vergleich: V3, reines V2, unveränderter zuletzt beobachteter Wert, OLS-AR(1) mit Konstante und ein getrennter Staatsanleihekurven-Proxy. Dieser Marktproxy enthält Laufzeit- und Risikoprämien und ist deshalb kein reiner erwarteter Leitzinspfad.

Backtests berücksichtigen angenommene Veröffentlichungstermine, nutzen aber überwiegend die aktuell revidierte Historie. Sie sind daher release-aware pseudo out of sample und kein vollständiger Echtzeit-Handelsbacktest. Ein Ensemble aus V3 und Marktproxy wird je Horizont durch eine auf [0,1] beschränkte Least-Squares-Gewichtung ausschließlich auf abgeschlossenen Backtestbeobachtungen bestimmt. Marktpfad und Ensemble gehen niemals in die historische Demand-/Supply-Zerlegung ein.

Tests prüfen: QZ-Eindeutigkeit/Residuen, Messgleichungen und Annualisierung, analytische Kalman-Innovationskovarianz, fehlende Beobachtungen, keine Zukunftsinformation im Trend, unvollständige Quartale, synthetische Schätzung/Varianzreproduktion, symmetrische Schockszenarien und Monte-Carlo-Momente. Ein schlechter realer Backtest ist ein inhaltliches Ergebnis und kein wegzuoptimierender Testfehler.

## Korrektur der historischen Informationsstände (22.09.2026)

V3 und V4 maskieren im Backtest jetzt auch die **Kernmessungen**, bevor BIP in
Outputlücken transformiert und das Strukturmodell gefiltert wird. Mangels
vollständiger historischer Veröffentlichungskalender gilt eine konservative,
fest definierte Verfügbarkeitsannahme: BIP und Quartalsinflation frühestens
90 Kalendertage nach Quartalsende, monatlich aggregierter US-Leitzins frühestens
31 Tage danach. Der EZB-Zins ist am Prognosestichtag beobachtbar. Diese Fristen
sind Modellannahmen, keine behaupteten exakten historischen Veröffentlichungstage.
Die Frist verschiebt nur den Zeitpunkt der Verfügbarkeit; sie rekonstruiert
keine ursprünglichen Daten-Vintages und macht Revisionen nicht rückgängig.

Das Prognosequartal bleibt auf dem Zeitraster. Noch nicht verfügbare Messungen
bleiben `NaN` im Kalman-Filter. Der direkte Ridge-Prädiktor verwendet für fehlende
aktuelle Eingangsgrößen den letzten beobachteten Wert; es erfolgt kein Backfill.
So beziehen sich alle Horizonte weiterhin auf denselben tatsächlichen Stichtag.

Ensemblegewichte werden ausschließlich aus früheren Starts mit bereits
abgeschlossenen und veröffentlichten Zielwerten geschätzt. Für Zielzinsen gilt
regionsübergreifend konservativ eine Frist von 31 Tagen nach Zielquartalsende.
Die ersten Ensembleprognosen entstehen deshalb später, wenn acht vollständige
verfügbare Trainingsfälle vorliegen. Ohne ausreichende Evidenz bleiben sie leer.

Backtestdateien tragen `information_set_version: 2`; alte oder nicht zuordenbare
V3-Zwischenstände werden beim Wiederaufnehmen abgelehnt. Ergebnisse vor dieser
Korrektur dürfen nicht mit den neu berechneten Resultaten vermischt werden.

Freigaben verlangen vollständige EA-/US-Daten, die primären Horizonte 1/2/4,
endliche Fehler- und Dichtekennzahlen sowie gültige Intervallabdeckung je Region
und Horizont. Fehlende Evidenz hält den Kandidatenstatus geschlossen.
