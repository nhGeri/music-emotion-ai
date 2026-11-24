# Javítási kísérletek összehasonlítása (2026-11-08)

Minden szám ugyanazon az 5 rögzített foldon készült, macro-F1 és első tipp pontosság (accuracy), az 5 fold átlaga ± szórás. A kísérletek előtanított hangmodell (CLAP, AST) nélkül futottak.

## Kiindulás: az F6 legjobb klasszikus modelljei

| Forrás | Modell | Macro-F1 | Első tipp |
| --- | --- | --- | --- |
| Dalszöveg | SVM | 0,442 ± 0,021 | 46,5% |
| Audio | XGBoost | 0,425 ± 0,038 | 43,9% |
| MIDI | Logisztikus regresszió | 0,365 ± 0,085 | 39,4% |

## Egy forráson belüli javítások

| Kísérlet | Tananyag | Forrás | Macro-F1 | Hatás |
| --- | --- | --- | --- | --- |
| PCA a pipeline-ban | PCA | Audio SVM | 0,411 ± 0,030 | a szóráson belül |
| PCA a pipeline-ban | PCA | Szöveg SVM | 0,419 ± 0,019 | rosszabb |
| `SelectKBest` | Regularizáció (kevesebb jellemző) | Audio / szöveg / MIDI | 0,407 / 0,430 / 0,343 | a szóráson belül |
| TF-IDF + logisztikus regresszió | Szövegfeldolgozás | Szöveg | 0,387 ± 0,034 | rosszabb |
| Saját neurális háló (dropout, weight decay, focal loss) | Neurális hálók, saját költségfüggvény | Audio / szöveg / MIDI | 0,410 / 0,408 / 0,351 | a szóráson belül |
| MiniLM finomhangolása | Előtanítás és finomhangolás | Szöveg | 0,406 ± 0,017 | rosszabb |
| CNN a spektrogramon | Konvolúciós hálók | Audio | 0,396 ± 0,034 | önmagában gyengébb |

A PCA-s, `SelectKBest`-es és TF-IDF-es mérések egy egyszeri kísérleti szkriptből származnak, nem része a repónak. A többi a `reports/results.csv`-ben van.

## Fúzió (`scripts/fuse.py`, [fusion_results.md](fusion_results.md))

| Források | Macro-F1 | Első tipp | Első két tipp között |
| --- | --- | --- | --- |
| Audio jellemzők + CNN | 0,444 ± 0,054 | 46,3% | 71,4% |
| Audio + szöveg | 0,482 ± 0,042 | 50,6% | 72,9% |
| Audio + CNN + szöveg + MIDI (átlag) | 0,484 ± 0,044 | 50,7% | 74,7% |
| Súlyozott (minden forrás) | 0,477 ± 0,031 | 50,0% | 73,4% |
| Stacking (minden forrás) | 0,497 ± 0,035 | 50,7% | 74,4% |

## Előtanított hangmodell: AST (`scripts/extract_ast.py`, `scripts/train.py --modality ast`)

Az `MIT/ast-finetuned-audioset-10-10-0.4593` modell a gép HuggingFace-gyorsítótárában már megvolt, letöltés nem kellett. A modellt nem tanítjuk tovább: a 30 s-os klip 10 s-os ablakaira kapott 768 dimenziós reprezentáció átlagán tanulnak a klasszikus modellek.

| Modell az AST jellemzőkön | Macro-F1 | Első tipp | Első két tipp között |
| --- | --- | --- | --- |
| XGBoost | 0,473 ± 0,041 | 48,5% | 74,8% |
| SVM | 0,465 ± 0,028 | 48,3% | 74,1% |
| Random Forest | 0,464 ± 0,020 | 48,0% | 72,9% |
| Logisztikus regresszió | 0,449 ± 0,023 | 46,3% | 72,5% |

Az AST a legerősebb egyedi forrás: a kézi audio jellemzők legjobbjánál (0,425) kb. 5 ponttal jobb.

| Fúzió | Macro-F1 | Első tipp | Első két tipp között |
| --- | --- | --- | --- |
| AST (4 modell átlaga) | 0,466 ± 0,048 | 48,2% | 74,7% |
| AST + szöveg | 0,508 ± 0,029 | 52,6% | 77,1% |
| **AST + szöveg + MIDI** | **0,519 ± 0,037** | **53,9%** | **77,1%** |
| Súlyozott (minden forrás) | 0,510 ± 0,043 | 53,3% | 77,9% |
| Stacking (minden forrás) | 0,522 ± 0,039 | 53,4% | 77,9% |

Az AST-vel az előtanított modell nélküli legjobb fúzióhoz (0,482–0,497) képest kb. 3 pont a javulás. A súlyozott fúzió a CNN-nek mind az 5 foldban 0 súlyt adott: az AST mellett a CNN nem ad hozzá új információt.

## Dallam-, hangnem-, ritmus- és dinamikajellemzők (`src/mer/features/melodic.py`)

Az eredeti cikkben a dallamból számolt jellemzők hozták a legtöbbet. 36 új kézi jellemző: dallam (harmonikus összegzéssel becsült hangmagasság-görbe: tartomány, lépések, ugrások, hangsűrűség, vibrato), hangnem (dúr/moll, a hangosztályok aránya az alaphanghoz igazítva), ritmus (perkusszív arány, lüktetés erőssége, tempóstabilitás) és dinamika (hangerő-tartomány, zajosság). Kinyerés: `scripts/extract_melodic.py`, kb. 1,3 s klipenként.

| Jellemzők | Legjobb modell | Macro-F1 | 4 modell átlaga |
| --- | --- | --- | --- |
| Csak az új jellemzők | Random Forest | 0,392 ± 0,024 | |
| Régi audio jellemzők | XGBoost | 0,425 ± 0,038 | 0,424 ± 0,057 |
| **Régi + új audio jellemzők** | XGBoost | **0,447 ± 0,053** | **0,454 ± 0,063** |

- A kézi audio jellemzők az új csoporttal **szignifikánsan javultak** (4 modell átlaga: +0,030; páros t-próba p = 0,022, McNemar p = 0,040).
- AST nélküli rendszer (audio + szöveg + MIDI): 0,480 → **0,498**, első tipp 50,6% → 51,7%. Ez a javulás már nem szignifikáns (McNemar p = 0,30).
- AST-vel nem javít: az AST + szöveg + MIDI 0,519, ha mellé tesszük a kézi audio + dallam jellemzőket is, 0,509. Az AST a dallam információjának nagy részét már tartalmazza.
- A dallamkövető a teljes keveréken csak közelítés, és a zöngésség-határ megengedő (a keretek kb. 96%-át dallamosnak veszi).

## Következtetés

- Egyértelmű javulást csak a források összekapcsolása hozott: kb. +5 pont macro-F1-ben, az első tipp 44–46%-ról kb. 51%-ra nőtt.
- A modellek finomítása egy forráson belül (regularizáció, dimenziócsökkentés, saját háló, saját költségfüggvény, finomhangolás) nem lépett túl a foldok közti szóráson.
- A CNN önmagában gyengébb, de a jellemzős audio modellekkel együtt kb. 2 pontot javít, mert más hibákat vét.
- A tanulási görbék nagy varianciát mutatnak: a modellek a tanító adatot jól megtanulják, de nem általánosítanak. Ezen több adat vagy erősebb, előtanított reprezentáció segíthet.
- Az előtanított AST ezt meg is erősítette: a legjobb rendszer macro-F1 0,52, első tipp kb. 54%, első két tipp kb. 77%.
- A CNN tanulási görbéje ([07_cnn_tanulasi_gorbek.png](figures/07_cnn_tanulasi_gorbek.png)) a 40. epochnál még emelkedik, hosszabb tanítás javíthat rajta. Két futása a GPU nem determinisztikus műveletei miatt kissé eltér (0,396 ± 0,034, illetve 0,394 ± 0,059).
- Sok kísérletet mértünk ugyanazokon a foldokon, ezért a legjobb számok enyhén optimisták lehetnek.
