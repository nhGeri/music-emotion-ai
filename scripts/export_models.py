"""F13: a végleges modellek tanítása mind a 892 dalon és mentése az apphoz.

Forrásonként (AST, MERT, dalszöveg, MIDI) hat modelltípus, a keresztvalidációban
leggyakrabban választott beállításokkal; az alkategória-SVM-ek a jellemző
szavakhoz; és az ajánlóhoz, illetve a hangulattérképhez szükséges referencia.

Kimenet (a models/ mappa nem kerül gitbe, kivéve a meta.json-t):
    models/<forrás>_<modell>.joblib
    models/<forrás>_subcat.joblib
    models/reference.parquet  – a 892 dal: cím, előadó, klaszter, a végleges
                                 rendszer keresztvalidált valószínűségei, térképkoordináták
    models/map.joblib         – a hangulattérkép vetítése (PCA)
    models/measures.parquet   – az energia és a táncolhatóság viszonyítási alapja
    models/meta.json

Futtatás (a scripts/train.py --modality ast/mert/lyrics/midi után):
    python scripts/export_models.py
"""

import ast as pyast
import json
import time
from collections import Counter

import joblib
import pandas as pd
from sklearn.decomposition import PCA

from mer import config, data, evaluate, fusion, measures
from mer.features import transcribe
from mer.labels import CLUSTER_NAMES, SUBCATEGORIES
from mer.models import classical

SOURCES = ("ast", "mert", "lyrics", "midi")
AUDIO_SOURCES = ("ast", "mert")  # a hang ág: ezek átlaga (reports/music_embeddings.md)
MODELS = ("logreg", "svm", "rf", "xgb", "knn", "mlp")
DEFAULT_MODELS = ("logreg", "svm", "rf", "xgb")
SUBCAT_SOURCES = ("ast", "lyrics")
CLOSE_MARGIN = 0.10  # F12: ennél kisebb különbségnél két klaszter


def common_params(results: pd.DataFrame, source: str, model: str) -> dict:
    chosen = results[(results["modality"] == source) & (results["model"] == model)]["best_params"]
    return pyast.literal_eval(Counter(chosen).most_common(1)[0][0])


def main() -> None:
    results = pd.read_csv(config.RESULTS_CSV)
    splits = data.load_splits().set_index("song_id")
    index = data.load_index().set_index("song_id")
    columns, scores = {}, {}

    for source in SOURCES:
        features = data.load_features(source)
        columns[source] = list(features.columns)
        x, y = features.to_numpy(), splits.loc[features.index, "cluster"].to_numpy() - 1
        for model in MODELS:
            start = time.perf_counter()
            fitted = classical.build(model).set_params(**common_params(results, source, model)).fit(x, y)
            joblib.dump(fitted, config.MODELS_DIR / f"{source}_{model}.joblib")
            part = results[(results["modality"] == source) & (results["model"] == model)]
            scores[f"{source}_{model}"] = {"macro_f1": round(part["macro_f1"].mean(), 3), "accuracy": round(part["accuracy"].mean(), 3)}
            print(f"{source:6} {model:6} {time.perf_counter() - start:5.1f} s", flush=True)
        if source in SUBCAT_SOURCES:
            categories = index.loc[features.index, "category"].to_numpy()
            subcat = classical.build("svm").set_params(**common_params(results, source, "svm")).fit(x, categories)
            joblib.dump(subcat, config.MODELS_DIR / f"{source}_subcat.joblib")

    # A végleges rendszer keresztvalidált valószínűségei: ezek a dalok „hangulat-ujjlenyomatai”
    def oof(source):
        frames = [pd.read_parquet(config.PREDICTIONS_DIR / f"{source}_{m}.parquet")[evaluate.PROBA_COLUMNS] for m in DEFAULT_MODELS]
        return fusion.late_fusion(frames)

    audio = fusion.late_fusion([oof(s) for s in AUDIO_SOURCES])
    final = fusion.late_fusion([audio, *(oof(s) for s in SOURCES if s not in AUDIO_SOURCES)]).loc[splits.index]
    projection = PCA(n_components=2, random_state=config.SEED).fit(final.to_numpy())
    coords = projection.transform(final.to_numpy())
    reference = pd.DataFrame({
        "title": index.loc[final.index, "title"].fillna("ismeretlen cím"),
        "artist": index.loc[final.index, "artist"].fillna("ismeretlen előadó"),
        "cluster": splits.loc[final.index, "cluster"],
        "category": index.loc[final.index, "category"],
        "map_x": coords[:, 0], "map_y": coords[:, 1],
    }, index=final.index).join(final)
    reference.to_parquet(config.MODELS_DIR / "reference.parquet")
    joblib.dump(projection, config.MODELS_DIR / "map.joblib")
    # Az energia és a táncolhatóság viszonyítási alapja: a 892 dal nyers mérőszámai
    measures.reference().to_parquet(config.MODELS_DIR / "measures.parquet")

    meta = {
        "clusters": {str(k): v for k, v in CLUSTER_NAMES.items()},
        "subcategories": SUBCATEGORIES,
        "sources": list(SOURCES),
        "audio_sources": list(AUDIO_SOURCES),
        "models": list(MODELS),
        "default_models": list(DEFAULT_MODELS),
        "feature_columns": columns,
        "close_margin": CLOSE_MARGIN,
        "ast_model": config.AST_MODEL,
        "mert_model": config.MERT_MODEL,
        "lyrics_model": config.LYRICS_MODEL,
        "whisper_model": transcribe.DEFAULT_MODEL,
        "cv_scores": scores,
        "final_system_cv": {"macro_f1": 0.547, "first_guess": 0.567, "top2": 0.778},
        "license": "A modellek a MIREX-like Mood Dataset (Panda et al., 2013, CC BY-NC-SA 4.0) alapján készültek; csak nem kereskedelmi célra.",
    }
    (config.MODELS_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("kész:", len(list(config.MODELS_DIR.glob("*.joblib"))), "modellfájl")


if __name__ == "__main__":
    main()
