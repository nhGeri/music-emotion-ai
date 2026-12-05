# Sebesség: gyors vagy teljes elemzés, melyik Whisper

Mérte: `scripts/speed_benchmark.py`, a Cloud Run-os Docker image-ben, a felhővel azonos keretek között (2 processzormag, 4 GB, GPU nélkül), a saját gépen. Két 3,5 perces teszthang (7 adatbázis-klip egymás után: egy énekes és egy „hangszeres” címkéjű). Egy futás változatonként, ezért ±10–20% ingadozás várható. A felhő gépei lassabbak: ott ugyanez kb. 2–3-szor ennyi ideig tart.

## Betöltés (egyszer, a szerver indulásakor)

| Lépés | Idő |
| --- | --- |
| Könyvtárak (PyTorch stb.) | 3.2 s |
| AST + MiniLM + saját modellek | 6.2 s |
| Whisper small | 2.0 s |
| Whisper base | 1.1 s |
| Whisper tiny | 0.7 s |

## Elemzés

Gyors: a kezdéstől 30 s. Teljes: az egész dal (itt 3,5 perc), 30 s-os szakaszokban.

| Változat | Énekes dal | Felismert szó | Hangszeres dal | Felismert szó |
| --- | --- | --- | --- | --- |
| gyors (Whisper nélkül) | 5.9 s | 0 | 5.4 s | 0 |
| gyors + tiny | 6.4 s | 41 | 10.0 s | 20 |
| gyors + base | 7.4 s | 41 | 9.3 s | 42 |
| gyors + small | 10.6 s | 42 | 14.4 s | 36 |
| teljes (Whisper nélkül) | 33.9 s | 0 | 30.7 s | 0 |
| teljes + tiny | 43.8 s | 152 | 38.1 s | 119 |
| teljes + base | 37.9 s | 191 | 60.8 s | 130 |
| teljes + small | 54.1 s | 89 | 63.8 s | 82 |

## A MERT beépítése után (AST + MERT a hang ágon)

Ugyanazon a két 3,5 perces hangon, ugyanígy (Docker, 2 mag, 4 GB, GPU nélkül), Whisper base-szel.
A hang ág szakaszonként az AST-n és a MERT-en tanult osztályozók átlaga.

| Változat | Énekes dal | Hangszeres dal | Előtte (csak AST) |
| --- | --- | --- | --- |
| gyors (Whisper nélkül) | 10.4 s | 10.0 s | 5.4–5.9 s |
| gyors + base | 11.7 s | 11.7 s | 7.4–9.3 s |
| teljes (Whisper nélkül) | 65.9 s | 63.2 s | 30.7–33.9 s |
| teljes + base | 71.8 s | 73.7 s | 37.9–60.8 s |

- Modellek betöltése (AST + MERT + MiniLM + saját modellek): 5.6 s; Whisper base: 0.8 s.
- Legnagyobb memóriahasználat: 2.4 GB (a Cloud Run gépe 4 GB).
- Az image tartalma: Python-könyvtárak 2.3 GB, előtanított modellek 0.92 GB (ebből a MERT ~0.38 GB),
  saját modellek 61 MB.
- A MERT egy 30 s-os szakaszon ~4 s-ot ad hozzá (2 magon). A gyors elemzés ezért ~4 s-mal hosszabb,
  a teljes (7 szakasz) nagyjából kétszer annyi ideig tart.

### Élesben, Cloud Runon (gyors elemzés, 30 s, Whisper base)

Két szintetikus próbahanggal, az első elemzés a bemelegítés után (a lap az elemzés idejét mutatja):

| Környezet | Idő |
| --- | --- |
| gen1 (gVisor homokozó), csak AST – korábban | ~11 s |
| gen1, AST + MERT | 30–31 s |
| gen2 (teljes Linux-kernel), AST + MERT | 16–25 s |

A MERT helyben (2 szálon) egy 30 s-os szakaszon ~3,6 s; ebből ~37% a nyers hangon futó konvolúciós rész.
Kipróbált, de elvetett gyorsítások: az ablakok együttes (batch) futtatása nem gyorsított (2,40 s → 2,45 s / 20 s hang);
az int8 kvantálás csak 19%-ot gyorsított, a jellemzők viszont eltértek (koszinusz-hasonlóság 0,989), ezért nem éri meg.
