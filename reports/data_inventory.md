# Adatleltár (F1)

Forrás: MIREX-like Mood Dataset (Panda et al., 2013), Kaggle `imsparsh/multimodal-mirex-emotion-dataset`, CC BY-NC-SA 4.0.
Generálta: `scripts/build_index.py`.

## Modalitások

| Modalitás | Fájl | Érvényes | Hibás |
| --- | --- | --- | --- |
| audio | 903 | 903 | 0 |
| lyrics | 764 | 764 | 0 |
| midi | 196 | 196 | 0 |

## Modalitás-átfedés

| Kombináció | Dalok |
| --- | --- |
| csak audio | 136 |
| audio + dalszöveg | 571 |
| audio + MIDI | 3 |
| mindhárom | 193 |

## Klaszter-eloszlás

| Klaszter | összes | dalszöveggel | MIDI-vel | mindhárom |
| --- | --- | --- | --- | --- |
| 1 – Magabiztos, szenvedélyes, lendületes | 170 | 135 | 45 | 44 |
| 2 – Vidám, barátságos, játékos | 164 | 138 | 45 | 43 |
| 3 – Melankolikus, keserédes, elgondolkodtató | 215 | 192 | 48 | 48 |
| 4 – Humorosan könnyed, szeszélyes | 191 | 173 | 33 | 33 |
| 5 – Agresszív, intenzív, feszült | 163 | 126 | 25 | 25 |

## Audio

- Hossz: 26.7–30.0 s (medián 29.7 s); 36 klip rövidebb 29 s-nál → a feldolgozásnál 30 s-ra paddeljük
- Előadók száma: 665 (6 dalnál hiányzik)
- Évek: 1927–2005

## Dalszöveg

- Szavak száma: 27–1415 (medián 201)

## MIDI

- Hangjegyek száma: 547–18673 (medián 3234)
- Hossz: 69–864 s (a MIDI a teljes dalt tartalmazhatja, nem csak a 30 s-os klipet)

## Duplikált dalok

Ugyanaz a dal több azonosító alatt (eltérő mp3 kódolás / kivágás, azonos szöveg vagy cím).
A splitelésnél a `dup_group` oszlop szerint egy foldba kerülnek.

| Csoport | song_id-k | Előadó – cím | Klaszterek | Ütközés |
| --- | --- | --- | --- | --- |
| 117 | 117, 783 | Creedence Clearwater Revival – Fortunate Son | 1, 5 | **igen** |
| 120 | 120, 245 | Bobby Fuller Four – I Fought the Law | 1, 2 | **igen** |
| 137 | 137, 167 | Thin Lizzy – Boys Are Back in Town | 1, 1 | nem |
| 182 | 182, 646 | Donovan [1] – Sunshine Superman | 2, 4 | **igen** |
| 391 | 391, 539 | Shaw, Sandie – (There's) Always Something There to Remind Me | 3, 3 | nem |
| 601 | 601, 692 | Lowe, Nick – Marie Provost | 4, 4 | nem |
| 606 | 606, 694 | Ian Dury & The Blockheads – Sex & Drugs & Rock & Roll | 4, 4 | nem |
| 769 | 769, 880 | New York Dolls – Personality Crisis | 5, 5 | nem |

## Hibás fájlok

Nincs betölthetetlen vagy bájtra azonos fájl.

Megjegyzés: a 009 és 097 MIDI-ben 127 feletti adatbájt van; a `data.load_midi` ezeket
levágja (mido `clip=True`), így mindkettő betölthető.
