# Nagyobb szövegmodell: MiniLM vagy mpnet?

Generálta: `scripts/eval_mpnet.py`. A `sentence-transformers/all-MiniLM-L6-v2` (384 dim., ~90 MB) és az `all-mpnet-base-v2` (768 dim., ~420 MB) összevetése, ugyanazokon a rögzített 5 foldon, ugyanazzal a hiperparaméter-kereséssel. Forrásonként a logisztikus regresszió, az SVM, a Random Forest és az XGBoost átlaga. A ± a foldok közti szórás.

## A szöveges ág önmagában (eredeti dalszöveg)

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Dalszöveg – MiniLM | 753 | 0.425 ± 0.044 | 44.9% | 67.8% |
| Dalszöveg – mpnet | 753 | 0.449 ± 0.041 | 47.0% | 69.9% |

Egyes modellek macro-F1-e:

| Szövegmodell | dummy | logreg | knn | svm | rf | xgb | mlp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | 0.184 | 0.422 | 0.348 | 0.442 | 0.389 | 0.380 | 0.408 |
| mpnet | – | 0.476 | 0.387 | 0.472 | 0.435 | 0.412 | 0.410 |

## Az ajánlott rendszer (AST + szöveg + MIDI)

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| AST + szöveg (MiniLM) + MIDI | 892 | 0.519 ± 0.037 | 53.9% | 77.1% |
| AST + szöveg (mpnet) + MIDI | 892 | 0.526 ± 0.038 | 54.7% | 76.9% |

## Az app helyzete: hang + Whisper base átirat, MIDI nélkül

Ahol a Whisper nem talál szöveget, csak az AST dönt.

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Csak AST | 892 | 0.466 ± 0.048 | 48.2% | 74.7% |
| AST + átirat (MiniLM) | 892 | 0.457 ± 0.039 | 48.4% | 72.9% |
| AST + átirat (mpnet) | 892 | 0.470 ± 0.039 | 49.5% | 74.2% |

## Sebesség (CPU, egy dalszöveg-darab beágyazása)

| Szövegmodell | Idő |
| --- | --- |
| MiniLM | 4 ms |
| mpnet | 32 ms |
