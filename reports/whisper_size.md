# Kisebb Whisper-modell: mennyit veszítünk?

Generálta: `scripts/whisper_size_eval.py`. A 892 db 30 s-os klipen, a rögzített 5 foldon (a ± a foldok közti szórás). A szöveges modellek az eredeti dalszövegen tanulnak, és a Whisper átiratát kapják, mint az appban; ahol a Whisper nem talál szöveget (8 szónál kevesebb), csak az AST dönt.

## Mennyi szöveget talál

| Rendszer | Szöveget talált | Szöveges dalokon | Hangszeres dalokon (téves) | Átlagos szószám |
| --- | --- | --- | --- | --- |
| tiny | 73% | 78% | 47% | 37 |
| base | 73% | 77% | 51% | 36 |
| small | 74% | 78% | 51% | 36 |

## Az app rendszere (hang + átirat)

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Csak AST (nincs Whisper) | 892 | 0.466 ± 0.048 | 48.2% | 74.7% |
| AST + Whisper tiny | 892 | 0.466 ± 0.040 | 48.8% | 73.2% |
| AST + Whisper base | 892 | 0.457 ± 0.039 | 48.4% | 72.9% |
| AST + Whisper small | 892 | 0.470 ± 0.034 | 49.4% | 73.2% |
| AST + eredeti dalszöveg (felső korlát) | 892 | 0.501 ± 0.030 | 52.0% | 76.9% |
