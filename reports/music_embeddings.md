# Zenei alapmodellek a hang ágon: AST, CLAP, MERT

Generálta: `scripts/eval_music_embeddings.py`. Mindhárom előtanított modell csak jellemzőt ad, a hangulatról ugyanaz a 4 saját osztályozó dönt, a rögzített 5 foldon (előadók szerint szétválasztva). A ± a foldok közti szórás.

- AST (`MIT/ast-finetuned-audioset-10-10-0.4593`): általános hangfelismerő, 768 dim. – a mostani rendszer.
- CLAP (`laion/clap-htsat-unfused`): hangot és szöveges leírást közös térbe képez, 512 dim.
- MERT (`m-a-p/MERT-v1-95M`): kifejezetten zenén, önfelügyelten tanult, 768 dim. (13 réteg átlaga).

## Csak a hang

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| CLAP zero-shot (nem saját modell, tanítás nélkül) | 892 | 0.162 ± 0.031 | 22.1% | 45.2% |
| AST | 892 | 0.466 ± 0.048 | 48.2% | 74.7% |
| CLAP | 892 | 0.479 ± 0.017 | 49.1% | 74.6% |
| MERT | 892 | 0.485 ± 0.009 | 49.8% | 72.5% |
| AST + CLAP | 892 | 0.475 ± 0.028 | 49.1% | 74.9% |
| AST + MERT | 892 | 0.499 ± 0.030 | 51.5% | 75.6% |
| CLAP + MERT | 892 | 0.492 ± 0.032 | 50.8% | 76.1% |
| AST + CLAP + MERT | 892 | 0.491 ± 0.033 | 50.7% | 75.6% |

Egyes osztályozók macro-F1-e:

| Hangmodell | logreg | knn | svm | rf | xgb | mlp |
| --- | --- | --- | --- | --- | --- | --- |
| AST | 0.449 | 0.433 | 0.465 | 0.464 | 0.473 | 0.447 |
| CLAP | 0.456 | 0.418 | 0.458 | 0.472 | 0.471 | 0.461 |
| MERT | 0.462 | 0.384 | 0.464 | 0.440 | 0.468 | 0.466 |

## Az ajánlott rendszer: hang + eredeti szöveg + MIDI

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| AST + szöveg + MIDI | 892 | 0.519 ± 0.037 | 53.9% | 77.1% |
| CLAP + szöveg + MIDI | 892 | 0.522 ± 0.019 | 54.1% | 77.0% |
| MERT + szöveg + MIDI | 892 | 0.531 ± 0.030 | 54.8% | 75.8% |
| AST + CLAP + szöveg + MIDI | 892 | 0.527 ± 0.020 | 54.8% | 77.9% |
| AST + MERT + szöveg + MIDI | 892 | 0.547 ± 0.032 | 56.7% | 77.8% |
| CLAP + MERT + szöveg + MIDI | 892 | 0.523 ± 0.037 | 54.4% | 79.3% |
| AST + CLAP + MERT + szöveg + MIDI | 892 | 0.535 ± 0.032 | 55.7% | 79.0% |

## Az app helyzete: hang + Whisper base átirat (MiniLM), MIDI nélkül

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| AST + átirat | 892 | 0.457 ± 0.039 | 48.4% | 72.9% |
| CLAP + átirat | 892 | 0.450 ± 0.040 | 47.5% | 72.2% |
| MERT + átirat | 892 | 0.476 ± 0.016 | 49.5% | 71.3% |
| AST + CLAP + átirat | 892 | 0.455 ± 0.035 | 48.4% | 74.1% |
| AST + MERT + átirat | 892 | 0.479 ± 0.036 | 50.2% | 74.2% |
| CLAP + MERT + átirat | 892 | 0.474 ± 0.021 | 49.8% | 74.5% |
| AST + CLAP + MERT + átirat | 892 | 0.468 ± 0.041 | 49.9% | 74.9% |
