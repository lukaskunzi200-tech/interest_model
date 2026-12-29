# Zinsmodell für EZB und Fed

Ein kleines neukeynesianisches Modell, das Leitzinsen aus Nachfrage- und Angebotsschocks erklärt und bis zu acht Quartale vorausrechnet. Zwei Datenfaktoren aus öffentlichen Reihen (EZB, Eurostat, FRED u. a.) stützen die Schocks.

![Leitzinsen und Projektion](outputs/v4_candidate/policy_rate_history.png)

## Ergebnis

Pseudo-Echtzeit-Backtest ab 2015, Fehler (RMSE) des Leitzinses am Quartalsende in Prozentpunkten:

| Region | Horizont | Strukturmodell | Marktvergleich (Zinskurve) |
|---|---:|---:|---:|
| Euroraum | 1 Quartal | **0,30** | 0,42 |
| Euroraum | 2 Quartale | **0,57** | 0,60 |
| Euroraum | 4 Quartale | **1,01** | 1,04 |
| USA | 1 Quartal | 1,06 | **0,29** |
| USA | 2 Quartale | 1,30 | **0,54** |
| USA | 4 Quartale | 1,53 | **1,14** |

Im Euroraum liegt das Modell auf ein Quartal vor dem Marktvergleich, danach nur knapp. In den USA verliert es klar.

## Grenzen

- Der Marktvergleich ist aus der Zinskurve abgeleitet, nicht aus OIS oder Futures.
- Veröffentlichungsfristen sind berücksichtigt, die historischen Werte sind aber überwiegend heute revidiert.
- Die Unsicherheitsbänder sind auf ein, zwei und vier Quartale schlecht kalibriert.
- Zinsuntergrenze, QE und Forward Guidance sind nicht eigens modelliert.
- Das Modell gilt deshalb als Kandidat. Alle offenen Punkte stehen im [Ergebnisbericht](outputs/v4_candidate/ERGEBNISSE.md).

## Ausführen

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt pytest && pip install -e . --no-deps
python -m pytest -q                 # Tests, ohne Daten und Netz
python -m zinsmodell.cli fetch      # öffentliche Daten laden, kein API-Schlüssel nötig
python -m zinsmodell.cli all        # vollständiger Lauf, rechenintensiv
```

Rohdaten liegen nicht im Repository. Neu geladene Daten können revidiert sein, die Ergebnisse weichen dann leicht ab.

## Aufbau

- `zinsmodell/`: Daten, Faktoren, Modell, Schätzung, Backtest, Prognose
- `tests/`: 60 Tests, darunter Vorzeichen der Schocks und Schutz vor Vorausschau
- [`METHODIK.md`](METHODIK.md): Gleichungen und Annahmen
- `outputs/v4_candidate/`: gespeicherte Ergebnisse

Entwickelt mit KI-Unterstützung (Claude Code).
