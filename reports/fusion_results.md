# Késői fúzió

Generálta: `scripts/fuse.py`. A modalitásokon belül a logisztikus regresszió, az SVM, a Random Forest és az XGBoost átlaga, a források között egyenlő súlyokkal. A hiányzó forrás kimarad az átlagból. A súlyozott és a stacking változat tanítható, a többi egyszerű átlag. A CNN és az előtanított AST külön forrásként szerepel, ha már lefutott (`scripts/train_cnn.py`, `scripts/extract_ast.py` + `scripts/train.py --modality ast`).

## Minden dal, amihez az adott forrás elérhető

| Források | Dal | Macro-F1 | Accuracy | Top-2 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Audio (jellemzők) | 892 | 0.424 ± 0.057 | 0.444 ± 0.057 | 0.686 ± 0.043 | 0.743 ± 0.019 |
| Audio (CNN) | 892 | 0.394 ± 0.059 | 0.420 ± 0.052 | 0.666 ± 0.046 | 0.729 ± 0.028 |
| Dalszöveg | 753 | 0.425 ± 0.044 | 0.449 ± 0.043 | 0.678 ± 0.037 | 0.741 ± 0.030 |
| MIDI | 193 | 0.347 ± 0.049 | 0.368 ± 0.050 | 0.596 ± 0.020 | 0.688 ± 0.042 |
| Audio + CNN | 892 | 0.440 ± 0.057 | 0.460 ± 0.057 | 0.707 ± 0.040 | 0.757 ± 0.023 |
| Audio + szöveg | 892 | 0.482 ± 0.042 | 0.506 ± 0.039 | 0.729 ± 0.029 | 0.792 ± 0.014 |
| Audio + szöveg + MIDI | 892 | 0.480 ± 0.043 | 0.506 ± 0.036 | 0.732 ± 0.028 | 0.793 ± 0.014 |
| Audio + CNN + szöveg + MIDI | 892 | 0.464 ± 0.050 | 0.485 ± 0.053 | 0.748 ± 0.030 | 0.795 ± 0.018 |
| Audio (AST) | 892 | 0.466 ± 0.048 | 0.482 ± 0.049 | 0.747 ± 0.011 | 0.792 ± 0.010 |
| AST + szöveg | 892 | 0.508 ± 0.029 | 0.526 ± 0.026 | 0.771 ± 0.029 | 0.813 ± 0.014 |
| AST + szöveg + MIDI | 892 | 0.519 ± 0.037 | 0.539 ± 0.034 | 0.771 ± 0.028 | 0.813 ± 0.015 |
| Minden forrás (AST-vel) | 892 | 0.493 ± 0.049 | 0.516 ± 0.049 | 0.776 ± 0.032 | 0.811 ± 0.012 |
| Audio + dallam (kézi) | 892 | 0.454 ± 0.063 | 0.467 ± 0.062 | 0.706 ± 0.044 | 0.756 ± 0.019 |
| Audio + dallam + szöveg + MIDI | 892 | 0.498 ± 0.045 | 0.517 ± 0.041 | 0.747 ± 0.024 | 0.801 ± 0.012 |
| AST + audio + dallam + szöveg + MIDI | 892 | 0.509 ± 0.034 | 0.530 ± 0.032 | 0.782 ± 0.016 | 0.818 ± 0.012 |
| Súlyozott (minden forrás) | 892 | 0.506 ± 0.037 | 0.530 ± 0.035 | 0.775 ± 0.017 | 0.815 ± 0.012 |
| Stacking (minden forrás) | 892 | 0.522 ± 0.046 | 0.534 ± 0.042 | 0.785 ± 0.018 | 0.812 ± 0.010 |

## Közös 190 dal

| Források | Dal | Macro-F1 | Accuracy | Top-2 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Audio (jellemzők) | 190 | 0.382 ± 0.091 | 0.406 ± 0.085 | 0.669 ± 0.049 | 0.721 ± 0.055 |
| Audio (CNN) | 190 | 0.347 ± 0.076 | 0.395 ± 0.084 | 0.648 ± 0.088 | 0.716 ± 0.052 |
| Dalszöveg | 190 | 0.436 ± 0.097 | 0.459 ± 0.090 | 0.648 ± 0.107 | 0.721 ± 0.072 |
| MIDI | 190 | 0.346 ± 0.049 | 0.369 ± 0.049 | 0.600 ± 0.021 | 0.691 ± 0.044 |
| Audio + CNN | 190 | 0.411 ± 0.098 | 0.437 ± 0.107 | 0.696 ± 0.100 | 0.736 ± 0.056 |
| Audio + szöveg | 190 | 0.472 ± 0.088 | 0.496 ± 0.091 | 0.727 ± 0.100 | 0.780 ± 0.065 |
| Audio + szöveg + MIDI | 190 | 0.462 ± 0.149 | 0.496 ± 0.123 | 0.743 ± 0.089 | 0.780 ± 0.063 |
| Audio + CNN + szöveg + MIDI | 190 | 0.447 ± 0.039 | 0.501 ± 0.050 | 0.732 ± 0.064 | 0.787 ± 0.055 |
| Audio (AST) | 190 | 0.432 ± 0.090 | 0.453 ± 0.088 | 0.696 ± 0.097 | 0.758 ± 0.068 |
| AST + szöveg | 190 | 0.437 ± 0.088 | 0.475 ± 0.063 | 0.728 ± 0.098 | 0.793 ± 0.055 |
| AST + szöveg + MIDI | 190 | 0.501 ± 0.078 | 0.538 ± 0.064 | 0.728 ± 0.091 | 0.790 ± 0.056 |
| Minden forrás (AST-vel) | 190 | 0.457 ± 0.064 | 0.495 ± 0.055 | 0.727 ± 0.070 | 0.787 ± 0.058 |
| Audio + dallam (kézi) | 190 | 0.435 ± 0.087 | 0.453 ± 0.080 | 0.695 ± 0.073 | 0.730 ± 0.055 |
| Audio + dallam + szöveg + MIDI | 190 | 0.503 ± 0.073 | 0.538 ± 0.070 | 0.727 ± 0.102 | 0.779 ± 0.056 |
| AST + audio + dallam + szöveg + MIDI | 190 | 0.503 ± 0.063 | 0.538 ± 0.049 | 0.717 ± 0.075 | 0.783 ± 0.061 |
| Súlyozott (minden forrás) | 190 | 0.495 ± 0.079 | 0.532 ± 0.048 | 0.743 ± 0.099 | 0.790 ± 0.058 |
| Stacking (minden forrás) | 190 | 0.487 ± 0.114 | 0.517 ± 0.087 | 0.733 ± 0.088 | 0.795 ± 0.051 |

## Választott súlyok

A súlyokat minden foldnál a többi négy fold jóslataiból választjuk (0,1-es lépésekkel), a stacking modell is csak azokból tanul.

- 0. fold: audio 0.4, cnn 0.0, ast 0.1, audio_melodic 0.0, lyrics 0.3, midi 0.2
- 1. fold: audio 0.1, cnn 0.0, ast 0.2, audio_melodic 0.1, lyrics 0.4, midi 0.2
- 2. fold: audio 0.2, cnn 0.0, ast 0.2, audio_melodic 0.0, lyrics 0.3, midi 0.3
- 3. fold: audio 0.2, cnn 0.0, ast 0.2, audio_melodic 0.0, lyrics 0.3, midi 0.3
- 4. fold: audio 0.2, cnn 0.0, ast 0.2, audio_melodic 0.0, lyrics 0.3, midi 0.3

## Mennyit tudnak egymás hibáiból javítani?

753 dalon, amihez hang és szöveg is van:

- az audio első tippje helyes: 43.6%
- a szöveg első tippje helyes: 44.9%
- legalább az egyik helyes: 65.1%
- mindkettő helyes: 23.4%
