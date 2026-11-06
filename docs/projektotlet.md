# Projektötlet – Multimodális zenei érzelemfelismerő AI

**Tárgy:** Bevezetés a Gépi tanulásba labor

## Probléma

Egy zeneszám érzelmi karaktere nemcsak a hangzásból, hanem a dalszövegből és a zenei szerkezetből
(harmónia, ritmus) is adódik. A cél egy olyan alkalmazás, amely egy zeneszámot az öt MIREX
érzelmi klaszter egyikébe sorol, és megmutatja, melyik információforrás mennyit számított.

## Adat

- **MIREX-like Mood Dataset** (Panda et al., 2013, Kaggle, CC BY-NC-SA 4.0):
  903 db 30 s-os audio klip, 764 dalszöveg, 196 MIDI; mindhárom modalitás 193 dalnál.
  Klaszterek: 170 / 164 / 215 / 191 / 163 dal – közel kiegyensúlyozott.

## Módszer

1. Feldolgozás: audio → MFCC, spektrális jellemzők, Mel-spektrogram; dalszöveg → TF-IDF,
   érzelmi lexikon, mondat-embedding; MIDI → hangmagasság-, ritmus-, harmónia-jellemzők.
2. Modellek modalitásonként: klasszikus ML (SVM, Random Forest, XGBoost), autoenkóder,
   konvolúciós háló a spektrogramon, rekurens háló az időbeli sorozatokon.
3. Multimodális fúzió (korai és késői), és annak mérése, hogy a modalitások kombinálása javít-e.
4. Kiértékelés: rétegzett 5-fold keresztvalidáció, macro-F1, konfúziós mátrix.

## Végtermék

Streamlit webalkalmazás (telefonról is használható): hangfájl feltöltése vagy mikrofonos felvétel,
opcionálisan dalszöveg és MIDI; eredményként a felismert érzelem, a valószínűségek és a
modalitásonkénti hozzájárulás. A modellek ONNX/joblib formátumban, Docker konténerben futnak.

## Referencia

Panda R., Malheiro R., Rocha B., Oliveira A., Paiva R. P. (2013): *Multi-Modal Music Emotion
Recognition: A New Dataset, Methodology and Comparative Analysis.* CMMR 2013.
