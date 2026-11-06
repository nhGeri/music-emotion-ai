# Kiértékelési protokoll (F5)

Generálta: `scripts/make_splits.py`.

## Metrikák

- **Fő metrika: macro-F1**, mert a klaszterek mérete eltér, és mindegyik egyformán számít.
- Mellette: accuracy, klaszterenkénti precision és recall, konfúziós mátrix, ROC/AUC (egy a többi ellen), top-2 pontosság.
- Az eredményt az 5 fold átlagaként és szórásaként közöljük.

## Felosztás

- `StratifiedGroupKFold`, 5 fold, seed 42.
- Rétegzés: klaszter + `has_midi`. A csoportok miatt ez közelítő, ezért az alábbi táblák a tényleges eloszlást mutatják.
- Csoport: azonos dal vagy azonos előadó. 634 csoport, ebből 172 többdalos; egy csoport mindig egy foldba kerül.
- Minden kísérlet ugyanezeket a foldokat használja; egy modalitás a foldon belül a neki elérhető dalokat kapja.
- A skálázást és minden tanítható lépést csak a tanító foldokon illesztünk.

## Kizárt dalok (11)

903 dalból 892 marad. A feature-fájlok változatlanok, a kizárást a `splits.csv` intézi.

| Dal | Cím | Klaszter | Ok |
| --- | --- | --- | --- |
| 117 | Fortunate Son | 1 | ütköző címke |
| 120 | I Fought the Law | 1 | ütköző címke |
| 167 | Boys Are Back in Town | 1 | duplikátum |
| 182 | Sunshine Superman | 2 | ütköző címke |
| 245 | I Fought the Law | 2 | ütköző címke |
| 539 | (There's) Always Something There to Remind Me | 3 | duplikátum |
| 646 | Sunshine Superman | 4 | ütköző címke |
| 692 | Marie Provost | 4 | duplikátum |
| 694 | Sex & Drugs & Rock & Roll | 4 | duplikátum |
| 783 | Fortunate Son | 5 | ütköző címke |
| 880 | Personality Crisis | 5 | duplikátum |

## Foldok

| Fold | Dal | Dalszöveg | MIDI | Mindhárom |
| --- | --- | --- | --- | --- |
| 0 | 179 | 155 | 39 | 38 |
| 1 | 179 | 150 | 39 | 38 |
| 2 | 178 | 152 | 39 | 39 |
| 3 | 178 | 148 | 38 | 37 |
| 4 | 178 | 148 | 38 | 38 |

**Összes dal klaszterenként:**

| Fold | K1 | K2 | K3 | K4 | K5 |
| --- | --- | --- | --- | --- | --- |
| 0 | 34 | 32 | 44 | 37 | 32 |
| 1 | 33 | 32 | 43 | 38 | 33 |
| 2 | 33 | 32 | 42 | 38 | 33 |
| 3 | 34 | 33 | 42 | 37 | 32 |
| 4 | 33 | 33 | 43 | 38 | 31 |

**MIDI-s dalok klaszterenként:**

| Fold | K1 | K2 | K3 | K4 | K5 |
| --- | --- | --- | --- | --- | --- |
| 0 | 9 | 9 | 10 | 6 | 5 |
| 1 | 8 | 9 | 10 | 7 | 5 |
| 2 | 9 | 9 | 9 | 7 | 5 |
| 3 | 9 | 9 | 9 | 6 | 5 |
| 4 | 8 | 9 | 10 | 7 | 4 |
