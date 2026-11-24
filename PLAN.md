# Multimodális zenei érzelemfelismerő AI – Projektterv

**Tárgy:** Bevezetés a Gépi tanulásba labor (féléves projekt)
**Adatbázis:** MIREX-like Mood Dataset (Panda et al., 2013) – Kaggle
**Végtermék:** Dockerizált **Streamlit webalkalmazás**, amely egy zeneszámot (audio, opcionálisan dalszöveg és MIDI) az 5 MIREX érzelmi klaszter egyikébe sorol, és megmutatja, melyik modalitás mennyit számított.

---

## 1. Követelmények → hol teljesítjük

| Tárgyi követelmény | Hol teljesül a projektben | Fázis |
| --- | --- | --- |
| Adatgyűjtés (publikus; a saját mérés a tárgy szerint csak „ha van rá lehetőség”) | Kaggle dataset; saját mérés nem lesz | F1 |
| Adatfeldolgozás (korreláció, normalizálás, hibás adatok, magasabb dimenziós reprezentáció) | Audio → Mel-spektrogram (2D), szöveg → embedding, MIDI → feature-vektor / piano-roll; korrelációs mátrix, outlier-szűrés, skálázás | F2–F4 |
| Adathalmaz szemléltetése (5. hét) | EDA notebook: eloszlások, modalitás-átfedés, PCA-ábrák, heatmapek | F5 |
| Modellek készítése | Logisztikus regresszió, kNN, SVM, Random Forest, XGBoost, CNN + fúzió | F6–F11 |
| Kezdeti modellek bemutatása (9. hét) | Baseline táblázat + első CNN eredmények | F6–F10 |
| Teljesítményanalízis, metrikák | Macro-F1, accuracy, precision/recall, konfúziós mátrix, ROC/AUC, modalitás-ablation, futásidő/méret | F12 |
| Modell becsomagolás | sklearn → `joblib`, PyTorch → `ONNX` (onnxruntime), metaadat JSON | F13 |
| Applikáció | Streamlit web app (telefonról is használható) | F14 |
| Docker | `Dockerfile` + `docker-compose.yml` | F15 |
| Valós eszközön tesztelés | Másik gépen Dockerből, telefonról LAN-on, opcionálisan Raspberry Pi | F16 |
| Bemutató (14. hét) | Élő demo, mások is kipróbálhatják | F17 |

### Modellkészlet (2026-11-06)

A tárgy a problémához illő algoritmusok kiválasztását és összehasonlítását kéri. Az órán tanult modellek mellett a Random Forest, az XGBoost és a kNN is bekerül a mérésekbe.

| Forrás | Bemenet | Modellek |
| --- | --- | --- |
| Audio | Kinyert jellemzők | Logisztikus regresszió (alapmodell), kNN, SVM (Gauss kernel), Random Forest, XGBoost |
| Audio | Log-Mel spektrogram | CNN |
| Dalszöveg | BERT-alapú mondat-embedding | Logisztikus regresszió, kNN, SVM, Random Forest, XGBoost |
| MIDI | Kinyert jellemzők | Logisztikus regresszió, kNN, SVM, Random Forest, XGBoost |
| Kombinálás | A modellek valószínűségei | Késői fúzió (átlag, súlyozott átlag) |

**Opcionális, ha marad idő:** autoenkóder, RNN (LSTM/GRU), saját költségfüggvény. A heti házi feladatok nem részei a projektnek.

---

## 2. Az adatbázis és ami belőle következik

| | Darabszám | Megjegyzés |
| --- | --- | --- |
| Audio (30 s klip) | 903 | minden dalhoz van |
| Dalszöveg | 764 | angol nyelvű |
| MIDI | 196 | csak kis részhalmaz |
| **Mindhárom modalitás** | **193** | ezen lehet *igazságosan* összehasonlítani a kombinációkat |

A duplikátumok kizárása (F5) után a kísérletek 892 dalon futnak: 753 dalszöveg, 193 MIDI, 190 dal mindhárom modalitással.

**5 MIREX klaszter:** 1 – magabiztos/szenvedélyes, 2 – vidám/játékos, 3 – melankolikus/keserédes, 4 – humoros/szeszélyes, 5 – agresszív/feszült.

**Ebből következő tervezési döntések:**

1. **Kicsi az adat → nem egyetlen train/test split**, hanem rögzített, rétegzett 5-fold keresztvalidáció (és ismételt futtatás több seeddel). Az eredményt *átlag ± szórás* formában közöljük. A foldokat egyszer generáljuk le és elmentjük (`data/splits.csv`), minden modell ugyanazt használja.
2. **A normalizálás/skálázás mindig csak a train foldon illesztődik** (sklearn `Pipeline`), különben adatszivárgás.
3. **Modalitásonként eltérő mintaszám** → két kiértékelési szint:
   - *A) Közös részhalmaz (190 dal):* A, L, M, A+L, A+M, L+M, A+L+M – ez a „tiszta” összehasonlítás.
   - *B) Teljes elérhető adat:* minden modalitás a saját maximumán tanul, a fúzió hiányzó modalitást is kezel.
4. **Nagy modell nulláról nem tanítható ennyi adaton** → előtanított reprezentációk (szöveges embedding, opcionálisan előtanított audio-embedding) + kis fejek; BERT finomhangolás csak kísérletként.
5. **Referencia:** az eredeti cikk audio-only ~44%, multimodális ~61% F-measure eredményt közölt (a pontos számokat és a protokollt a cikkből ellenőrizzük, mielőtt összevetjük).

---

## 3. Rendszerarchitektúra

```mermaid
flowchart LR
    subgraph Input
        A[Audio<br/>mp3/wav/mikrofon]
        L[Dalszöveg<br/>opcionális]
        M[MIDI<br/>opcionális]
    end
    subgraph Feldolgozás
        A --> AF[librosa: MFCC, chroma,<br/>spektrális, tempo, RMS]
        A --> AS[Log-Mel spektrogram<br/>128 × T]
        L --> LF[Mondat-embedding<br/>BERT-alapú]
        M --> MF[pretty_midi: hangmagasság,<br/>ritmus, velocity, harmónia]
    end
    subgraph Modellek
        AF --> AM1[LogReg / kNN / SVM /<br/>Random Forest / XGBoost]
        AS --> AM2[CNN – ONNX]
        LF --> LM[Ugyanez az 5 modell]
        MF --> MM[Ugyanez az 5 modell]
    end
    AM1 --> F[Késői fúzió<br/>átlag / súlyozott átlag]
    AM2 --> F
    LM --> F
    MM --> F
    F --> R[Klaszter + valószínűségek<br/>+ modalitás-hozzájárulás]
```

**Fő elv – késői fúzió (late fusion):** minden modalitásnak saját modellje van, ami valószínűségeket ad az 5 klaszterre. A fúzió ezeket kombinálja. Előnye: ha a felhasználó csak audiót tölt fel, a rendszer akkor is működik (csak az elérhető modalitásokat kombinálja), és a hozzájárulások közvetlenül megjeleníthetők. Összehasonlításként korai fúziót (feature-összefűzés) is kipróbálunk.

**Közös `Predictor` osztály** (`src/mer/inference.py`): ugyanaz a kód fut a kiértékelő szkriptben, a Streamlit appban és a Dockerben – így ami a teszten működik, az az appban is.

### Mappastruktúra

```
Music Emotion AI/
├── data/                  # NEM kerül gitbe
│   ├── raw/               # Kaggle letöltés változatlanul
│   ├── interim/           # index.csv, splits.csv
│   ├── processed/         # feature-ök (.parquet), spektrogramok (.npy)
├── notebooks/             # 01_eda, 02_audio, 03_lyrics, 04_midi, 05_results
├── src/mer/
│   ├── config.py          # utak, mintavételi frekvencia, seed, klaszternevek
│   ├── data.py            # index építés, betöltés, splitek
│   ├── features/          # audio.py, lyrics.py, midi.py
│   ├── models/            # classical.py, cnn.py
│   ├── fusion.py
│   ├── evaluate.py        # CV, metrikák, ábrák
│   └── inference.py       # Predictor
├── scripts/               # build_index, extract_audio/lyrics/midi, analyze_features, train, evaluate, export
├── models/                # exportált artefaktumok (.joblib, .onnx, meta.json)
├── reports/               # results.csv, figures/
├── app/streamlit_app.py
├── tests/
├── Dockerfile, docker-compose.yml
├── requirements.txt
└── README.md
```

### Technológiai stack

Python 3.11 · librosa · pretty_midi · pandas · scikit-learn · xgboost · PyTorch · sentence-transformers · matplotlib/seaborn · onnx + onnxruntime · Streamlit · Docker

(A gyakorlat sklearn/TensorFlow/PyTorch példákat mutat – a mély modellekhez PyTorch-ot választunk, mert az ONNX export egyszerű és a Raspberry Pi-n is fut.)

---

## 4. Lépésenkénti terv

Minden fázis végén: **kimenet** (amit le kell tenni) és **kész, ha** (ellenőrizhető feltétel). A hetek a tárgy ütemtervéhez igazodnak.

### F0 – Környezet és repó (1. hét)
- [x] `git init`, `.gitignore` (data/, models/*.onnx nagy fájlok, .venv)
- [x] virtuális környezet, `requirements.txt` (+ `requirements.lock.txt` pontos verziókkal), `pyproject.toml`, mappastruktúra, `src/mer/config.py`
- [x] ffmpeg telepítése (mp3 dekódoláshoz Windowson kell) – már telepítve volt
- [x] `tests/test_env.py` füstteszt – 4/4 zöld; torch 2.11 + CUDA (RTX 3060) működik
- **Kimenet:** üres, de futtatható projektváz. **Kész, ha:** `python -c "import librosa, pretty_midi, sklearn, torch"` hiba nélkül fut.

### F1 – Adatgyűjtés (2. hét – projektötlet leadása)
- [x] Kaggle dataset letöltése `data/raw/dataset/`-ba (`imsparsh/multimodal-mirex-emotion-dataset`), a mappaszerkezet és a címkefájlok feltérképezése
- [x] `scripts/build_index.py` → `data/interim/index.csv`: címke, alkategória, cím/előadó/év, fájlutak, `has_*`, validálási adatok, `dup_group`, `label_conflict`
- [x] Hibás/hiányzó fájlok ellenőrzése, duplikátumok → [reports/data_inventory.md](reports/data_inventory.md)
  - 2 MIDI (009, 097) hibás bájtokat tartalmaz → `data.load_midi` megjavítja, mind a 196 használható
  - 8 dal kétszer szerepel; **3 párnál eltér a klaszter** (címkezaj) → split-eléskor egy csoportba kerülnek
  - 36 klip 26.7–29 s hosszú → feldolgozáskor 30 s-ra paddeljük
- Saját mérés nem lesz: a Kaggle adatbázisra építünk (döntés: 2026-11-06)
- [x] Projektötlet egyoldalas leírása leadásra → [docs/projektotlet.md](docs/projektotlet.md)
- **Kimenet:** `index.csv`, adatleltár-táblázat. **Kész, ha:** minden sor betölthető, a modalitás-átfedés számai ismertek. ✅ (`tests/test_data.py`)

### F2 – Audio feldolgozás – idősoros adat (2. hét)
- [x] Egységesítés: mono, 22 050 Hz, legfeljebb 30 s, csúcsra normalizálás; a padding csak a spektrogramot érinti, a kézi jellemzőket a padding nélküli jelből számoljuk
- [x] Kézi feature-ök (`features/audio.py`): MFCC (20) + delta, chroma, spectral centroid/bandwidth/rolloff/contrast, ZCR, RMS, tempo, onset strength → keretenkénti értékekből átlag, szórás, (min/max) → 142 elemű vektor
- [x] Log-Mel spektrogram (128 mel sáv) mentése `.npy`-ba a CNN-hez (**magasabb dimenziós reprezentáció**), (128, 1292) float16, -80–0 dB
- **Kimenet:** `processed/audio_features.parquet`, `processed/mels/*.npy` (`scripts/extract_audio.py`, kb. 7 perc). **Kész, ha:** 903 sor, nincs NaN. ✅ (`tests/test_audio_features.py`)

### F3 – Szöveges adat feldolgozása (3. hét)
- [x] Tisztítás: `[Chorus]`, `Verse 2:`, `(x3)` jellegű címkék törlése (a szavak 0,27%-a); a stop szavak maradnak, mert a BERT természetes mondatokon dolgozik
- [x] BERT-alapú mondat-embedding (`all-MiniLM-L6-v2`, 384 dimenzió); a hosszú szövegeket legfeljebb 150 szavas darabokban kódoljuk, és átlagoljuk
- **Kimenet:** `processed/lyrics_embeddings.parquet` (`scripts/extract_lyrics.py`). **Kész, ha:** 764 sor, nincs NaN. ✅ (`tests/test_lyrics_features.py`)

### F4 – MIDI feldolgozás, dimenziók, hibás adatok (4. hét)
- [x] `features/midi.py` (pretty_midi, 39 jellemző): hangmagasság-statisztikák és tartomány, pitch-class hisztogram, hangközök, hangsűrűség, hosszak, velocity statisztikák, tempó, becsült hangnem és dúr/moll, polifónia, hangszer-programok
- [x] Korrelációs vizsgálat (erősen korrelált feature-ök kiszűrése), kiugró értékek vizsgálata (IQR), skálázási stratégia (StandardScaler a pipeline-ban)
- [x] Dimenziócsökkentés vizsgálata: PCA (megőrzött variancia)
- **Kimenet:** `processed/midi_features.parquet` (`scripts/extract_midi.py`), [reports/feature_analysis.md](reports/feature_analysis.md), `reports/dropped_features.json` (`scripts/analyze_features.py`). **Kész, ha:** 196 sor, dokumentált szűrési döntések. ✅ (`tests/test_midi_features.py`, `tests/test_selection.py`)

### F5 – EDA, szemléltetés, kiértékelési protokoll (5. hét – határidő: adathalmaz szemléltetése)
- [x] `notebooks/01_eda.ipynb`: klaszter-eloszlás, modalitás-átfedés (a négy kombináció oszlopdiagramja, mert minden dalhoz van hang), feature-ök klaszterenkénti boxplotjai, korrelációs heatmap, PCA-ábrák modalitásonként klaszterenkénti paneleken, példa spektrogramok klaszterenként
- [x] Metrikák rögzítése: **macro-F1 (fő metrika)**, accuracy, klaszterenkénti precision/recall, konfúziós mátrix, ROC/AUC, top-2 pontosság
- [x] `data/interim/splits.csv`: 5-fold, seed 42, `StratifiedGroupKFold`. Egyetlen csoportoszlop: az azonos dalok és az azonos előadók dalai egy csoportba kerülnek (634 csoport), a duplikátumpár összeköti az előadó eltérő írásmódjait is. Rétegzés: klaszter + `has_midi`
- [x] Duplikátumok: az 5 azonos címkéjű párból egy példány marad, a 3 ütköző pár mind a 6 dala kimarad. 892 dal marad (753 szöveg, 193 MIDI, 190 mindhárom). A kizárást a `splits.csv` intézi, a feature-fájlok érintetlenek
- **Kimenet:** bemutatható EDA notebook + ábrák (`reports/figures`), [reports/evaluation_protocol.md](reports/evaluation_protocol.md) (`scripts/make_splits.py`). **Kész, ha:** a splitek fixek és minden későbbi kísérlet ezeket használja. ✅ (`tests/test_data.py`)

### F6 – Klasszikus baseline-ok (5–6. hét)
- [x] `scripts/train.py --modality audio|lyrics|midi --model ...`, a modellek a `src/mer/models/classical.py`, a mérés a `src/mer/evaluate.py` fájlban
- [x] Modellek a Modellkészlet táblázat szerint: logisztikus regresszió, kNN, SVM (Gauss kernel), Random Forest, XGBoost – mind sklearn `Pipeline`-ban, hiperparaméter-keresés csak a train foldon belül, a csoportok megtartásával; viszonyítási alapként vak tippelés
- [x] Minden futás eredménye → `reports/results.csv` (modalitás, modell, fold, metrikák), a tesztdalok valószínűségei a fúzióhoz → `data/processed/predictions/`
- [x] Szivárgás-ellenőrzés kevert címkékkel: ROC AUC 0,47–0,54, tehát a véletlen szintje
- Legjobb macro-F1: audio XGBoost 0,425 ± 0,038; dalszöveg SVM 0,442 ± 0,021; MIDI logisztikus regresszió 0,365 ± 0,085; vak tippelés kb. 0,2. A modellek közti különbségek többsége a szóráson belül van, a statisztikai összevetés az F12 feladata
- **Kimenet:** [reports/baseline_results.md](reports/baseline_results.md). **Kész, ha:** van egy táblázat: modalitásonként a legjobb baseline macro-F1 ± szórás. ✅ (`tests/test_models.py`)

**Javítási kísérletek (2026-11-08):** PCA, `SelectKBest`, TF-IDF, saját neurális háló (`src/mer/models/mlp.py`, focal loss), a MiniLM finomhangolása (`scripts/finetune_lyrics.py`) és a CNN. Egyik sem javított egy forráson belül a szóráson túl; a fúzió kb. +5 pontot hozott. Összehasonlítás: [reports/improvements.md](reports/improvements.md). **Előtanított hangmodell (2026-11-08, döntés: a gépen már meglévő AST, letöltés nélkül):** `src/mer/features/ast.py`, `scripts/extract_ast.py`; egyedül macro-F1 0,473 (XGBoost), AST + szöveg + MIDI fúzió 0,519, első tipp 53,9%, top-2 77,1%. **Tanári döntés (2026-11-19):** az előtanított AST elfogadott, de csak információkinyerésre: jellemzőket adhat, a választ (a klasztert) nem adhatja meg. Ezért csak a belső reprezentációját (embedding) használjuk, a saját modelljeink döntenek; az AST hangulatcímkéi nem kerülnek a modellbe. Az AST külön forrásként szerepel, így az eredmények vele és nélküle is összevethetők (nélküle a legjobb rendszer 0,48–0,50).

**Diagnosztika az F6 után (2026-11-07):** a tanulási görbék nagy varianciát mutatnak (audio SVM: tanító macro-F1 0,89, teszt 0,42), és a teszt eredmény még lassan nő az adat mennyiségével. A PCA, a `SelectKBest` és a TF-IDF nem hozott a szóráson túli javulást, ezért a következő lépés az erősebb, előtanított reprezentáció.

### F7 – Autoenkóder (opcionális, ha marad idő)
- [ ] Denoising autoenkóder az audio (és MIDI) feature-vektorokra → latens reprezentáció → klasszifikáló
- **Kész, ha:** összevetve a nyers feature-ös baseline-nal (`results.csv`-ben).

### F8 – Konvolúciós háló (7. hét)
- [x] 2D CNN a log-Mel spektrogramon (4 konv. blokk, BatchNorm, Dropout) – `src/mer/models/cnn.py`, `scripts/train_cnn.py`; macro-F1 0,396 ± 0,034, a jellemzős audio modellekkel átlagolva 0,444
- [x] Augmentáció a kis adat miatt: véletlen 10 s-os kivágások tanításkor (csak a klip valódi részéből, a padding nélkül), SpecAugment (idő/frekvencia maszk); predikciókor 5 s-onként léptetett ablakok átlaga; a legjobb epochot a tanító adatból leválasztott validációs csoportokon választjuk
- [x] Tanulási görbék: [reports/figures/07_cnn_tanulasi_gorbek.png](reports/figures/07_cnn_tanulasi_gorbek.png) – a 40. epochnál még emelkednek, hosszabb tanítás javíthat
- **Kész, ha:** CNN eredmény a táblában, tanulási görbék elmentve. ✅ (`tests/test_cnn.py`)

### F9 – Rekurens háló (opcionális, ha marad idő)
- [ ] GRU/LSTM keretenkénti MFCC-sorozaton
- **Kész, ha:** összevetve a CNN-nel és az aggregált feature-ös modellekkel.

### F10 – Pipeline és kezdeti modellek (9. hét – kezdeti modellek bemutatása)
- [ ] Opcionális: saját költségfüggvény a CNN-hez, ha az alap cross-entropy gyengén teljesít
- [ ] Teljes pipeline: nyers fájl → feature → modell egyetlen hívással (`Predictor` első változata)
- [ ] **Bemutató anyag:** baseline táblázat + első CNN eredmények
- **Kész, ha:** a 9. heti bemutató diái elkészültek.

### F11 – Multimodális fúzió
- [x] Korai fúzió: feature-összefűzés → logisztikus regresszió (`scripts/fusion_matrix.py`); minden kombinációban gyengébb vagy egyenlő a későinél
- [x] Késői fúzió: (a) valószínűségek átlaga (`src/mer/fusion.py`, `scripts/fuse.py`, [reports/fusion_results.md](reports/fusion_results.md)), audio + szöveg macro-F1 0,482, accuracy 50,6%, top-2 72,9%; (b) a többi fold jóslatain választott súlyozott átlag és stacking – mindkettő kész, egyik sem jobb érdemben az átlagnál
- [x] Hiányzó modalitás kezelése: az átlag csak a meglévő modalitásokból számol
- [x] **Kísérleti mátrix** a közös 190 dalon: A, L, M, A+L, A+M, L+M, A+L+M × (korai, késői), kézi és AST audióval is → [reports/fusion_matrix.md](reports/fusion_matrix.md)
- **Válasz a kérdésre** (kézi audióval, logreg, macro-F1 a közös 190 dalon):
  - *Javít-e a multimodalitás?* Igen: a legjobb egyedi forrás 0,405 (szöveg), A + L + M késői fúzióval 0,485, AST-vel és 4 modellel 0,501. A szórás 190 dalon nagy (0,02–0,15), de a javulás iránya minden kombinációban ugyanaz.
  - *Melyik modalitás mennyit?* A szöveg hozzáadása a hanghoz a legtöbb: A → A + L +0,087. A MIDI hozzáadása A + L-hez +0,015, ez a szóráson belül van; a MIDI egyedül 0,371, de kevés dalhoz van.
  - *Korai vagy késői?* Késői: az A + M korai fúzió 0,354, a késői 0,429. A korai fúzió csak azokon a dalokon tanulhat, amelyekhez minden forrás megvan (A + M esetén 193), és a források dimenziószáma nagyon eltér (pl. 140 + 39), míg a késői minden forrást a saját összes dalán tanítja.
- **Kész, ha:** a kísérleti mátrix kitöltve; megválaszolható: *javít-e a multimodalitás, és melyik modalitás mennyit?* ✅

### F12 – Teljesítményanalízis és modellválasztás
- [x] Összefoglaló táblázat és oszlopdiagram (macro-F1 ± szórás) az összes modellre → `reports/figures/08_modellek_osszevetese.png`
- [x] Konfúziós mátrixok → `reports/figures/09_konfuzios_matrixok.png`: a K3 a legkönnyebb (recall 81%), a K1 a legnehezebb (38%); K1 ↔ K5 (20% / 18%) és K2 → K4 (18%) keveredik, a K2 és a K4 még gyakrabban csúszik K3 felé
- [x] Statisztikai összevetés: páros t-próba a foldokon és McNemar-próba a dalokon (Wilcoxon 5 foldon nem érhet el p < 0,05-öt). Az AST + szöveg + MIDI jobb az AST nélküli változatnál (McNemar p = 0,035) és a csak AST-nél (p < 0,001)
- [x] Hibaelemzés: a legmagabiztosabb tévedések listája; a biztosság jól jelzi a találatot (> 0,5 → 73–75%, < 0,3 → 32%); jellemző-fontosság Random Foresttel → `reports/figures/10_jellemzo_fontossag.png`
- [x] Top-2 pontosság és az app „közel van” határa: két klaszter, ha az első két valószínűség különbsége < 0,10 (a dalok 42%-a; a helyes klaszter 66,7%-ban köztük van)
- [ ] Whisper-átirat hatása: az F14-ben, ha a Whisper bekerül az appba
- [x] Gyakorlati szempontok (CPU): AST 1,8–2,3 s/dal, teljes becslés 2,3–2,8 s/dal; a 12 modell kb. 29 MB + AST 331 MB + MiniLM kb. 90 MB
- [x] Összevetés az eredeti 2013-as cikkel (a PDF-ből ellenőrizve): eltérő protokoll (20 × 10-fold, előadó-szétválasztás nem említve, jellemzőválasztás ugyanazon a CV-n); dalszövegben jobbak vagyunk (44,2% vs. 33,7%), mindhárom forrással 50,1% vs. a cikk 40,2% (jellemzőválasztás nélkül) / 61,2% (melodikus jellemzőkkel és jellemzőválasztással)
- [x] Utólagos javítás (2026-11-21): dallam-, hangnem-, ritmus- és dinamikajellemzők (`src/mer/features/melodic.py`, 36 jellemző) a cikk melodikus jellemzői mintájára. A kézi audio jellemzőket szignifikánsan javítja (0,424 → 0,454, McNemar p = 0,04), az AST nélküli rendszert 0,480 → 0,498-ra; az AST-s rendszeren nem javít → [reports/improvements.md](reports/improvements.md)
- **Döntés:** AST + dalszöveg + MIDI késői fúzió, egyenlő súlyokkal, forrásonként a logisztikus regresszió, SVM, Random Forest és XGBoost átlaga. Tartalék változat AST nélkül: kézi audio + dallam jellemzők + szöveg + MIDI (macro-F1 0,498).
- **Kimenet:** [notebooks/05_results.ipynb](notebooks/05_results.ipynb). **Kész, ha:** indokoltan kiválasztott végleges modellek modalitásonként + fúziós módszer. ✅

### F13 – Modell becsomagolás
- [ ] A végleges modellek újratanítása a teljes adaton
- [ ] sklearn pipeline-ok → `joblib`; PyTorch CNN → `ONNX` (onnxruntime-mal futtatva)
- [ ] `models/meta.json`: klaszternevek, feature-verzió, mintavételi frekvencia, fúziós súlyok, metrikák
- [ ] Teszt: az ONNX kimenete megegyezik a PyTorch kimenetével (tolerancián belül); a `Predictor` mintafájlokra helyes formátumú választ ad
- **Kész, ha:** `python -m mer.inference song.mp3` torch nélkül (csak onnxruntime-mal) is predikciót ad az audio ágon.

### F14 – Webalkalmazás (10–11. hét)
- [ ] Streamlit app: audio feltöltés (mp3/wav) **vagy mikrofonos felvétel**, opcionális dalszöveg beillesztés, opcionális MIDI feltöltés
- [ ] Dalszöveg forrása: a megadott szöveg az elsődleges; ha nincs, a Whisper kiírja a dalból, és a felhasználó javíthatja; ha nincs érthető ének, a szöveges ág kimarad (a hangszeres részeken kitalált szöveget szűrni kell)
- [ ] Eredmény: előrejelzett klaszter + leírás, valószínűségi oszlopdiagram, modalitásonkénti hozzájárulás, spektrogram megjelenítése
- [ ] Két klaszter kijelzése: ha a második valószínűség közel van az elsőhöz, mindkettő megjelenik, a domináns elöl (a határ az F12-ből jön)
- [ ] Hosszabb dal esetén: 30 s-os ablakokra bontás, átlagolás (opcionálisan érzelem az idő függvényében)
- [ ] Visszajelzés gomb („Egyetértesz?”) – a bemutatón mások próbálgatásaiból új címkézett adat gyűlik
- [ ] Mobilon is használható elrendezés (a mobilapp-követelményt reszponzív webappal fedjük le)
- **Kész, ha:** egy ismeretlen dalra az app Whisper nélkül 5 mp-en belül eredményt ad; a Whisperrel mért időt külön rögzítjük.

### F15 – Docker (13. hét)
- [ ] `Dockerfile` (python:3.11-slim + ffmpeg + libsndfile), CPU-s függőségek, a szöveges embedding modell és a Whisper modell letöltése build időben
- [ ] `docker-compose.yml`, a dataset **nem** kerül az image-be (csak a modellek)
- **Kész, ha:** `docker compose up` után a `localhost:8501` működik egy tiszta gépen.

### F16 – Valós eszközön tesztelés (12–13. hét)
- [ ] Futtatás egy másik gépen Dockerből
- [ ] Elérés telefonról ugyanazon a hálózaton, mikrofonos felvétellel
- [ ] Opcionális: Raspberry Pi (ARM image, onnxruntime) – inferencia-idő mérése
- [ ] Tesztjegyzőkönyv: eszköz, válaszidő, sikeres/hibás esetek
- **Kész, ha:** legalább két különböző eszközön dokumentáltan működik.

### F17 – Bemutató (14. hét)
- [ ] README: telepítés, futtatás, eredmények összefoglalója
- [ ] Diák: probléma → adat → feldolgozás → modellek → eredmények → demo
- [ ] Élő demo + QR-kód az apphoz, hogy a többiek is kipróbálhassák
- **Kész, ha:** a teljes demo internet nélkül, laptopról is lefut.

---

## 5. Kockázatok és kezelésük

| Kockázat | Kezelés |
| --- | --- |
| Kevés MIDI (~193) → instabil eredmények | Ismételt CV, szórás közlése, egyszerű modellek MIDI-re |
| Kis adathalmaz → mély modellek túltanulnak | Augmentáció, előtanított embeddingek, erős regularizáció, early stopping |
| Zajos címkék (a MIREX-klaszterek tag-alapúak) | Konfúziós mátrix elemzése, realisztikus elvárások (~45–65% macro-F1) |
| mp3 dekódolás Windowson | ffmpeg telepítése az F0-ban |
| Nagy Docker image (torch + transformers) | CPU-only torch, vagy a szöveg-encoder ONNX exportja |
| Szerzői jog | A dataset nem kerül a repóba / image-be / appba |
| A szöveges ág angol dalszövegekre épül | Felületen jelezni, hogy más nyelvű daloknál nem megbízható |
| A Whisper-átirat hibás vagy lassú (ének zene mellett, gyenge gép) | Javítható szöveg az appban, hatás mérése az F12-ben, kisebb Whisper-változat, végső esetben a szöveges ág kikapcsolása |

---

## 6. Nyitott kérdések

- [ ] Hányadik hétnél tart most a félév? (Ehhez igazítjuk a tempót – ha már előrébb jár, F6–F10 összevonható.)
- [ ] Pontos Kaggle link / letöltött mappa helye
- [ ] Kötelező-e a mobilapp vagy elég a reszponzív webapp? (A leírás szerint a három közül egy elég.)
- [ ] Van-e Raspberry Pi hozzáférés a laborban?
