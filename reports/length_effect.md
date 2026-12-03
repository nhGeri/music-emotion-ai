# Mennyit számít a bemenet hossza?

Generálta: `scripts/length_effect.py`. A modellek a teljes anyagon tanulnak, a tesztdalok kapnak rövidebb bemenetet. Forrásonként a logisztikus regresszió, az SVM, a Random Forest és az XGBoost átlaga.

## Dalszöveg (753 dal)

| Bemenet | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- |
| 25 szó | 0.321 | 36.3% | 59.7% |
| 50 szó | 0.357 | 39.3% | 63.1% |
| 100 szó | 0.381 | 41.6% | 65.7% |
| 200 szó | 0.424 | 44.9% | 67.6% |
| teljes | 0.421 | 44.6% | 69.3% |

## Hang, AST (892 dal)

| Bemenet | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- |
| 10 s | 0.450 | 46.3% | 72.9% |
| 20 s | 0.459 | 48.0% | 74.0% |
| 30 s | 0.473 | 48.8% | 74.4% |
