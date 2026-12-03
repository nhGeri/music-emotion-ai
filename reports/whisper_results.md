# Whisper-átirat a szöveges ágon

Generálta: `scripts/eval_transcripts.py`. Átirat: `scripts/transcribe_clips.py` (faster-whisper small, beam 1, a 30 s-os klipeken). Szöveget talált, ha legalább 8 szót felismert.

## Felismerés

Az adatbázis szerint van-e dalszöveg, és a Whisper talált-e:

| Rendszer | Whisper nem talált | Whisper talált szöveget |
| --- | --- | --- |
| nincs dalszöveg | 68 | 71 |
| van dalszöveg | 164 | 589 |

## A szöveges ág önmagában

Csak azok a dalok (589), amelyeknek van eredeti dalszövege, és a Whisper is talált szöveget:

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Eredeti dalszöveg (tanítás és teszt) | 589 | 0.403 ± 0.050 | 43.3% | 69.9% |
| Tanítás eredetin, teszt átiraton | 589 | 0.308 ± 0.044 | 35.8% | 59.6% |
| Tanítás és teszt is átiraton | 589 | 0.293 ± 0.024 | 33.1% | 57.1% |

## Az appnak megfelelő rendszer: hang + átirat, MIDI nélkül

Mind a 892 dalon. Ahol a Whisper nem talál szöveget, csak az AST dönt.

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Csak AST | 892 | 0.466 ± 0.048 | 48.2% | 74.7% |
| AST + eredeti dalszöveg (ahol van) | 892 | 0.501 ± 0.030 | 52.0% | 76.9% |
| AST + átirat (tanítás eredetin) | 892 | 0.470 ± 0.034 | 49.4% | 73.2% |
| AST + átirat (tanítás átiraton) | 892 | 0.461 ± 0.058 | 48.0% | 74.0% |
