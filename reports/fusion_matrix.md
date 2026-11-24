# Kísérleti mátrix (F11)

Generálta: `scripts/fusion_matrix.py`.

Minden cella ugyanazon a **190 dalon** mér, amelyekhez hang, dalszöveg és MIDI is van, így a sorok összevethetők. A tanítás mindig a kombináció összes elérhető dalán történik (pl. A + L esetén 753 dalon), csak a mérés szűkül a közös dalokra. Érték: macro-F1 ± szórás az 5 foldon, zárójelben az első tipp pontossága. A foldonként kb. 38 tesztdal miatt a szórás nagy, kb. 0,05 alatti különbség nem tekinthető valódinak.

Jelölés: A = audio, L = dalszöveg, M = MIDI. Egy forrásnál a korai és a késői logreg oszlop ugyanazt a modellt jelenti.

## Audio = kézi jellemzők

| Források | Korai fúzió (logreg) | Késői fúzió (logreg) | Késői fúzió (4 modell) |
| --- | --- | --- | --- |
| A | 0.383 ± 0.110 (40%) | 0.383 ± 0.110 (40%) | 0.382 ± 0.091 (41%) |
| L | 0.405 ± 0.066 (44%) | 0.405 ± 0.066 (44%) | 0.436 ± 0.097 (46%) |
| M | 0.371 ± 0.089 (40%) | 0.371 ± 0.089 (40%) | 0.346 ± 0.049 (37%) |
| A + L | 0.454 ± 0.088 (48%) | 0.470 ± 0.076 (49%) | 0.472 ± 0.088 (50%) |
| A + M | 0.354 ± 0.071 (39%) | 0.429 ± 0.088 (45%) | 0.424 ± 0.100 (46%) |
| L + M | 0.407 ± 0.057 (43%) | 0.443 ± 0.036 (46%) | 0.436 ± 0.083 (47%) |
| A + L + M | 0.428 ± 0.079 (46%) | 0.485 ± 0.024 (51%) | 0.462 ± 0.149 (50%) |

## Audio = előtanított AST jellemzők

| Források | Korai fúzió (logreg) | Késői fúzió (logreg) | Késői fúzió (4 modell) |
| --- | --- | --- | --- |
| A | 0.407 ± 0.120 (44%) | 0.407 ± 0.120 (44%) | 0.432 ± 0.090 (45%) |
| L | 0.405 ± 0.066 (44%) | 0.405 ± 0.066 (44%) | 0.436 ± 0.097 (46%) |
| M | 0.371 ± 0.089 (40%) | 0.371 ± 0.089 (40%) | 0.346 ± 0.049 (37%) |
| A + L | 0.464 ± 0.098 (49%) | 0.478 ± 0.109 (50%) | 0.437 ± 0.088 (47%) |
| A + M | 0.356 ± 0.077 (39%) | 0.410 ± 0.080 (45%) | 0.413 ± 0.114 (45%) |
| L + M | 0.407 ± 0.057 (43%) | 0.443 ± 0.036 (46%) | 0.436 ± 0.083 (47%) |
| A + L + M | 0.457 ± 0.107 (49%) | 0.478 ± 0.092 (52%) | 0.501 ± 0.078 (54%) |
