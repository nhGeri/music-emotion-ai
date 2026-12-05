"""Szavak súlya hangulatonként: TF-IDF + lineáris modell a dalszövegen.

A MiniLM a szöveg egészének „jelentését” adja egy vektorban. Ez a kísérlet
a másik utat méri: minden hangulathoz megtanulja, mely szavak (és szópárok)
mennyire jellemzők rá, és ezek súlyozott összegéből becsül.
  * TF-IDF + logisztikus regresszió: hangulatonként egy súly minden szóra;
  * TF-IDF + Complement Naive Bayes: a szavak hangulatonkénti gyakoriságából.

Ugyanazokon a rögzített foldokon, a beállításokat a tanító részen keresve
(előadók szerint csoportosított belső felosztással), mint a többi modellnél.
Megnézi azt is, hogy a dúr/moll hangnem mennyire függ össze a hangulattal.

Kimenet: reports/word_weights.md

Futtatás:
    python scripts/eval_word_weights.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_mpnet import saved, score, table  # noqa: E402

from mer import config, data, evaluate, fusion  # noqa: E402
from mer.features.lyrics import clean_lyrics  # noqa: E402
from mer.labels import cluster_name  # noqa: E402

TRANSCRIPTS = config.WHISPER_TRANSCRIPTS.with_name("whisper_transcripts_base.parquet")
REPORT = config.ROOT / "reports" / "word_weights.md"
TFIDF = {"sublinear_tf": True, "min_df": 2, "max_df": 0.8, "strip_accents": "unicode"}
MODELS = {
    "logreg": (
        lambda seed: LogisticRegression(max_iter=4000, class_weight="balanced", random_state=seed),
        {"clf__C": [0.3, 1.0, 3.0, 10.0], "tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__stop_words": [None, "english"]},
    ),
    "nb": (
        lambda seed: ComplementNB(),
        {"clf__alpha": [0.1, 0.3, 1.0], "tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__stop_words": [None, "english"]},
    ),
}


def pipeline(name: str, seed: int) -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(**TFIDF)), ("clf", MODELS[name][0](seed))])


def cross_predict(name, texts, heard, splits):
    """Foldonként keresés + tanítás az eredeti szövegen; jóslás az eredeti szövegre és az átiratra."""
    songs = splits.loc[texts.index]
    y, groups, folds = songs["cluster"].to_numpy() - 1, songs["group"].to_numpy(), songs["fold"].to_numpy()
    on_text, on_heard, chosen = [], [], []
    for k in range(config.N_FOLDS):
        train = folds != k
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.SEED + k)
        search = GridSearchCV(pipeline(name, config.SEED + k), MODELS[name][1], scoring="f1_macro", cv=inner, n_jobs=-1)
        search.fit(texts[train].tolist(), y[train], groups=groups[train])
        chosen.append(search.best_params_)
        test_ids = texts.index[~train]
        on_text.append(pd.DataFrame(search.predict_proba(texts[~train].tolist()), index=test_ids,
                                    columns=evaluate.PROBA_COLUMNS))
        heard_ids = heard.index[splits.loc[heard.index, "fold"] == k]
        on_heard.append(pd.DataFrame(search.predict_proba(heard[heard_ids].tolist()), index=heard_ids,
                                     columns=evaluate.PROBA_COLUMNS))
    return pd.concat(on_text).sort_index(), pd.concat(on_heard).sort_index(), chosen


def top_words(texts: pd.Series, splits: pd.DataFrame, n: int = 12) -> dict[int, list[str]]:
    """Az összes dalon tanított, csak szavas logisztikus regresszió legnagyobb súlyú szavai hangulatonként."""
    model = pipeline("logreg", config.SEED).set_params(
        tfidf__ngram_range=(1, 1), tfidf__stop_words="english", clf__C=3.0)
    model.fit(texts.tolist(), splits.loc[texts.index, "cluster"].to_numpy())
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coef = model.named_steps["clf"].coef_
    return {c: list(vocab[np.argsort(coef[i])[::-1][:n]]) for i, c in enumerate(model.named_steps["clf"].classes_)}


def mode_by_cluster(splits: pd.DataFrame) -> pd.DataFrame:
    melodic = pd.read_parquet(config.MELODIC_FEATURES).set_index("song_id")
    melodic = melodic[melodic.index.isin(splits.index)]
    frame = pd.DataFrame({"cluster": splits.loc[melodic.index, "cluster"], "major": melodic["key_is_major"] > 0.5})
    return frame.groupby("cluster")["major"].agg(["mean", "size"])


def main() -> None:
    splits = data.load_splits().set_index("song_id")
    index = data.load_index().set_index("song_id")
    ids = data.load_features("lyrics").index
    texts = pd.Series([clean_lyrics(data.read_text(config.ROOT / index.loc[i, "lyrics_path"])) for i in ids], index=ids)
    transcripts = pd.read_parquet(TRANSCRIPTS).set_index("song_id")
    heard = transcripts.loc[transcripts["has_lyrics"] & transcripts.index.isin(splits.index), "text"]

    ast_audio, midi, minilm = saved("ast"), saved("midi"), saved("lyrics")
    minilm_heard = None
    text_rows = {"MiniLM (a mostani)": score(minilm, splits)}
    system_rows = {"AST + MiniLM + MIDI (a mostani)": score(fusion.late_fusion([ast_audio, minilm, midi]), splits)}
    app_rows = {"Csak AST": score(ast_audio, splits)}
    chosen_all = {}
    for name, label in (("logreg", "Szósúlyok (TF-IDF + logreg)"), ("nb", "Szósúlyok (TF-IDF + Naive Bayes)")):
        words, words_heard, chosen = cross_predict(name, texts, heard, splits)
        chosen_all[label] = chosen
        both = fusion.late_fusion([minilm, words])
        text_rows[label] = score(words, splits)
        text_rows[f"MiniLM + {label}"] = score(both, splits)
        system_rows[f"AST + (MiniLM + {label}) + MIDI"] = score(fusion.late_fusion([ast_audio, both, midi]), splits)
        app_rows[f"AST + átirat ({label})"] = score(fusion.late_fusion([ast_audio, words_heard]), splits)
        print(label, text_rows[label], flush=True)

    # Az app mostani rendszere ugyanígy (MiniLM az átiraton), a whisper_size.md-ből
    sys.argv = [sys.argv[0]]
    from whisper_size_eval import embeddings  # noqa: E402
    from eval_transcripts import cross_predict as minilm_cross  # noqa: E402
    from mer.features import lyrics  # noqa: E402
    minilm_heard = minilm_cross(data.load_features("lyrics"), embeddings(transcripts.loc[splits.index], lyrics.load_encoder()), splits)
    app_rows = {"Csak AST": app_rows.pop("Csak AST"),
                "AST + átirat (MiniLM, a mostani)": score(fusion.late_fusion([ast_audio, minilm_heard]), splits), **app_rows}

    words = top_words(texts, splits)
    modes = mode_by_cluster(splits)
    report = "\n".join([
        "# Szavak súlya hangulatonként (TF-IDF) a MiniLM mellett",
        "",
        "Generálta: `scripts/eval_word_weights.py`. A rögzített 5 foldon, a beállításokat a tanító részen keresve, "
        "előadók szerint csoportosított belső felosztással. A ± a foldok közti szórás.",
        "",
        "## A szöveges ág (eredeti dalszöveg)",
        "",
        table(text_rows),
        "",
        "## Az ajánlott rendszer (AST + szöveg + MIDI)",
        "",
        table(system_rows),
        "",
        "## Az app helyzete: hang + Whisper base átirat",
        "",
        table(app_rows),
        "",
        "## Mely szavak jellemzők az egyes hangulatokra?",
        "",
        "Az összes dalon tanított, csak szavas modell legnagyobb pozitív súlyú szavai (angol töltelékszavak nélkül):",
        "",
        "| Hangulat | Legjellemzőbb szavak |",
        "| --- | --- |",
        *[f"| {cluster_name(c)} | {', '.join(w)} |" for c, w in words.items()],
        "",
        "## Dúr vagy moll?",
        "",
        "A hangfelvételből becsült hangnem (`key_is_major`) aránya hangulatonként:",
        "",
        "| Hangulat | Dúr | Dal |",
        "| --- | --- | --- |",
        *[f"| {cluster_name(c)} | {row['mean']:.0%} | {int(row['size'])} |" for c, row in modes.iterrows()],
        "",
        "Választott beállítások foldonként:",
        "",
        *[f"- {label}: " + "; ".join(str(p) for p in chosen) for label, chosen in chosen_all.items()],
        "",
    ])
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
