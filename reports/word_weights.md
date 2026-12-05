# Szavak súlya hangulatonként (TF-IDF) a MiniLM mellett

Generálta: `scripts/eval_word_weights.py`. A rögzített 5 foldon, a beállításokat a tanító részen keresve, előadók szerint csoportosított belső felosztással. A ± a foldok közti szórás.

## A szöveges ág (eredeti dalszöveg)

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| MiniLM (a mostani) | 753 | 0.425 ± 0.044 | 44.9% | 67.8% |
| Szósúlyok (TF-IDF + logreg) | 753 | 0.399 ± 0.021 | 42.2% | 65.5% |
| MiniLM + Szósúlyok (TF-IDF + logreg) | 753 | 0.426 ± 0.049 | 45.0% | 68.8% |
| Szósúlyok (TF-IDF + Naive Bayes) | 753 | 0.380 ± 0.038 | 41.3% | 63.3% |
| MiniLM + Szósúlyok (TF-IDF + Naive Bayes) | 753 | 0.437 ± 0.041 | 46.2% | 68.8% |

## Az ajánlott rendszer (AST + szöveg + MIDI)

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| AST + MiniLM + MIDI (a mostani) | 892 | 0.519 ± 0.037 | 53.9% | 77.1% |
| AST + (MiniLM + Szósúlyok (TF-IDF + logreg)) + MIDI | 892 | 0.503 ± 0.050 | 52.3% | 77.2% |
| AST + (MiniLM + Szósúlyok (TF-IDF + Naive Bayes)) + MIDI | 892 | 0.513 ± 0.047 | 53.2% | 77.0% |

## Az app helyzete: hang + Whisper base átirat

| Rendszer | Dal | Macro-F1 | Első tipp | Első két tipp |
| --- | --- | --- | --- | --- |
| Csak AST | 892 | 0.466 ± 0.048 | 48.2% | 74.7% |
| AST + átirat (MiniLM, a mostani) | 892 | 0.457 ± 0.039 | 48.4% | 72.9% |
| AST + átirat (Szósúlyok (TF-IDF + logreg)) | 892 | 0.466 ± 0.059 | 48.3% | 75.0% |
| AST + átirat (Szósúlyok (TF-IDF + Naive Bayes)) | 892 | 0.471 ± 0.045 | 48.9% | 74.0% |

## Mely szavak jellemzők az egyes hangulatokra?

Az összes dalon tanított, csak szavas modell legnagyobb pozitív súlyú szavai (angol töltelékszavak nélkül):

| Hangulat | Legjellemzőbb szavak |
| --- | --- |
| Magabiztos, lendületes | baby, til, gonna, born, na, ain, till, love, daughter, doin, lonely, stop |
| Vidám, barátságos | baby, girl, happy, lovin, gonna, music, good, whoa, leave, hat, day, wah |
| Melankolikus, elgondolkodtató | ve, wait, fall, home, wind, winter, time, hard, words, walk, maybe, wife |
| Humoros, szeszélyes | cat, beautiful, morning, did, jump, bird, saying, knows, given, does, met, dog |
| Agresszív, feszült | fuck, cuz, head, fa, gun, spread, ha, whore, tears, control, taste, law |

## Dúr vagy moll?

A hangfelvételből becsült hangnem (`key_is_major`) aránya hangulatonként:

| Hangulat | Dúr | Dal |
| --- | --- | --- |
| Magabiztos, lendületes | 70% | 167 |
| Vidám, barátságos | 70% | 162 |
| Melankolikus, elgondolkodtató | 68% | 214 |
| Humoros, szeszélyes | 58% | 188 |
| Agresszív, feszült | 53% | 161 |

Választott beállítások foldonként:

- Szósúlyok (TF-IDF + logreg): {'clf__C': 0.3, 'tfidf__ngram_range': (1, 1), 'tfidf__stop_words': 'english'}; {'clf__C': 0.3, 'tfidf__ngram_range': (1, 1), 'tfidf__stop_words': 'english'}; {'clf__C': 0.3, 'tfidf__ngram_range': (1, 1), 'tfidf__stop_words': 'english'}; {'clf__C': 0.3, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': None}; {'clf__C': 0.3, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': None}
- Szósúlyok (TF-IDF + Naive Bayes): {'clf__alpha': 0.3, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': None}; {'clf__alpha': 0.1, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': 'english'}; {'clf__alpha': 0.3, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': 'english'}; {'clf__alpha': 0.1, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': None}; {'clf__alpha': 0.3, 'tfidf__ngram_range': (1, 2), 'tfidf__stop_words': None}
