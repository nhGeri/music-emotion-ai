# Jellemzők vizsgálata (F4)

Generálta: `scripts/analyze_features.py`.

## Döntések

- **Korreláció:** a gyakorlatilag konstans és az |r| ≥ 0,95 oszlopokat eldobjuk (`dropped_features.json`).
- **Kiugró értékek:** megtartjuk. Valódi dalok szélsőséges értékei, nem mérési hibák; a betöltés hibáit az F1 kiszűrte.
- **Skálázás:** `StandardScaler` a pipeline-ban, csak a train foldon illesztve. Az SVM-hez, a kNN-hez és a logisztikus regresszióhoz kell.
- **PCA:** a tanításnál opcionális hiperparaméter, az ábrákhoz az F5 használja.

## audio

- 903 dal, 142 jellemző
- Konstans oszlop: 0
- Kiugró értékek (1,5·IQR): 1.9%; szélsőséges (3·IQR): 0.1%
- Legkiugróbb dal: 558 (jellemzőinek 23%-a kiugró)
- PCA: 90% varianciához 56, 95%-hoz 77 főkomponens kell
- Erősen korrelált (|r| ≥ 0.95), eldobva: 2

| Eldobott | Megtartott párja | \|r\| |
| --- | --- | --- |
| rolloff_mean | centroid_mean | 0.971 |
| rolloff_min | centroid_min | 0.957 |

**A klaszterekkel legerősebben összefüggő jellemzők (ANOVA):**

| Jellemző | F | p |
| --- | --- | --- |
| contrast_3_mean | 58.2 | 1.1e-43 |
| contrast_2_mean | 45.6 | 6.3e-35 |
| contrast_4_mean | 39.6 | 1.5e-30 |
| zcr_mean | 37.5 | 5.3e-29 |
| contrast_5_mean | 31.2 | 2.2e-24 |
| centroid_mean | 31.1 | 2.7e-24 |
| mfcc_2_mean | 25.3 | 6.5e-20 |
| chroma_4_mean | 24.1 | 5.8e-19 |
| mfcc_delta_6_std | 21.5 | 6.4e-17 |
| mfcc_1_mean | 21.4 | 6.8e-17 |

## midi

- 196 dal, 39 jellemző
- Konstans oszlop: 0
- Kiugró értékek (1,5·IQR): 4.2%; szélsőséges (3·IQR): 2.0%
- Legkiugróbb dal: 552 (jellemzőinek 18%-a kiugró)
- PCA: 90% varianciához 22, 95%-hoz 27 főkomponens kell
- Erősen korrelált (|r| ≥ 0.95), eldobva: 0


**A klaszterekkel legerősebben összefüggő jellemzők (ANOVA):**

| Jellemző | F | p |
| --- | --- | --- |
| tempo | 8.8 | 1.6e-06 |
| note_length_mean | 7.4 | 1.6e-05 |
| pc_rel_9 | 7.1 | 2.3e-05 |
| pc_rel_4 | 6.5 | 6.9e-05 |
| pitch_mean | 6.4 | 7.5e-05 |
| is_major | 6.2 | 1.0e-04 |
| drum_density | 6.2 | 1.1e-04 |
| share_bass | 5.2 | 5.1e-04 |
| note_density | 5.1 | 6.6e-04 |
| silence_ratio | 5.0 | 6.9e-04 |

## lyrics

- 764 dal, 384 jellemző
- Konstans oszlop: 3
- Kiugró értékek (1,5·IQR): 0.8%; szélsőséges (3·IQR): 0.0%
- Legkiugróbb dal: 741 (jellemzőinek 4%-a kiugró)
- PCA: 90% varianciához 160, 95%-hoz 204 főkomponens kell
