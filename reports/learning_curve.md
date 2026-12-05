# Tanulási görbe: több adattal mennyit javulna?

Generálta: `scripts/learning_curve.py`. A rögzített 5 foldon a teszt fold változatlan, a tanító részből osztályarányosan 20–100%-ot használunk. Forrásonként logreg, SVM, RF és XGBoost átlaga, a keresztvalidációban választott beállításokkal. A cellákban a teszt macro-F1 foldátlaga, zárójelben ugyanez a tanító dalokon (a kettő közti rés a túlillesztés mértéke).

| Tanító rész | Dal | AST | MERT | AST + MERT (hang ág) | Teljes rendszer (+ szöveg + MIDI) |
| --- | --- | --- | --- | --- | --- |
| 20% | 143 | 0.424 (1.00) | 0.408 (1.00) | 0.424 (1.00) | 0.444 (1.00) |
| 40% | 286 | 0.451 (1.00) | 0.442 (1.00) | 0.464 (1.00) | 0.515 (1.00) |
| 60% | 428 | 0.483 (0.98) | 0.457 (1.00) | 0.496 (1.00) | 0.521 (1.00) |
| 80% | 571 | 0.459 (0.98) | 0.471 (1.00) | 0.483 (1.00) | 0.515 (1.00) |
| 100% | 714 | 0.473 (0.98) | 0.485 (1.00) | 0.496 (1.00) | 0.548 (1.00) |

![Tanulási görbe](figures/13_tanulasi_gorbe.png)

A 80%-ról 100%-ra lépés változása (teszt macro-F1): AST: +0.014, MERT: +0.014, AST + MERT (hang ág): +0.013, Teljes rendszer (+ szöveg + MIDI): +0.032.
