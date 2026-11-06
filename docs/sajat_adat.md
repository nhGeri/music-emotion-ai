# Saját mérés – címkézési útmutató

A tárgy kéri, hogy a publikus adat mellett, ha lehet, saját mérést is végezzünk. Nálunk ez egy
**20–30 dalos, kézzel címkézett teszthalmaz**. Csak a végső kiértékelésnél használjuk (F12), hogy
lássuk, mennyire általánosít a modell a Kaggle dataseten kívüli, mai zenére.

## 1. Dalok kiválasztása

- 20–30 dal, lehetőleg **klaszterenként 4–6**, hogy mind az öt érzelem szerepeljen.
- Vegyes stílus és korszak (a Kaggle dataset 1927–2005 közötti, főleg angol nyelvű).
- Ha a dalszöveg-modellt is tesztelni akarjuk: angol nyelvű dalok, a szöveget `own_XXX.txt` néven a
  `data/own/lyrics/` mappába kell tenni.
- A fájlnév formája lehetőleg `Előadó - Cím.mp3` – a szkript ebből tölti ki az előadót és a címet.

## 2. Klipek kivágása

```bash
python scripts/prepare_own.py clips "C:/út/a/zenékhez"
```

Alapból a dal közepéről vág 30 mp-et (mint a MIREX klipek). Ha a refrén máshol van: `--start 60`.

## 3. Címkézés (2–3 ember, egymástól függetlenül)

Mindenki meghallgatja a **30 s-os klipet** (nem az egész dalt), és a `data/own/labels.csv` saját
`rater_N` oszlopába beírja a legjobban illő klaszter számát. Ne beszéljétek meg előre!

| # | Klaszter | Kulcsszavak (MIREX) |
| --- | --- | --- |
| 1 | Magabiztos, szenvedélyes | passionate, rousing, confident, boisterous, rowdy |
| 2 | Vidám, barátságos | rollicking, cheerful, fun, sweet, amiable/good-natured |
| 3 | Melankolikus, keserédes | literate, poignant, wistful, bittersweet, autumnal, brooding |
| 4 | Humoros, szeszélyes | humorous, silly, campy, quirky, whimsical, witty, wry |
| 5 | Agresszív, feszült | aggressive, fiery, tense/anxious, intense, volatile, visceral |

## 4. Végleges címke

```bash
python scripts/prepare_own.py finalize
```

A `cluster` oszlop a többségi szavazat lesz; döntetlennél üres marad (ezt a dalt kihagyjuk vagy
újracímkézzük). Az `agreement` a címkézők egyetértése – az átlaga maga is érdekes eredmény a
bemutatón („az emberek is csak X%-ban értenek egyet”).

## 5. Mikrofonos felvételek

Néhány (5–10) klipet hangszóróból lejátszva telefonnal/laptop mikrofonnal is vegyünk fel, és
ugyanígy dolgozzuk fel. Ezzel mérjük, mennyire bírja a modell a zajt – az appban is ez lesz a
valós használati eset.

**Szerzői jog:** a saját klipek és a dalszövegek nem kerülnek a git repóba (`data/` gitignore-olt).
