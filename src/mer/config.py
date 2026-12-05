"""Közös beállítások: utak, audio paraméterek, seed, klaszternevek.

Minden szkript és notebook innen olvassa a konstansokat, hogy a feldolgozás
a tanításnál és az appban garantáltan ugyanaz legyen.
"""

from pathlib import Path

# --- Utak ---
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = RAW_DIR / "dataset"  # a Kaggle zip kicsomagolva
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OWN_DIR = DATA_DIR / "own"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

INDEX_CSV = INTERIM_DIR / "index.csv"
SPLITS_CSV = INTERIM_DIR / "splits.csv"
RESULTS_CSV = REPORTS_DIR / "results.csv"
AUDIO_FEATURES = PROCESSED_DIR / "audio_features.parquet"
MELS_DIR = PROCESSED_DIR / "mels"
LYRICS_EMBEDDINGS = PROCESSED_DIR / "lyrics_embeddings.parquet"
LYRICS_MPNET_EMBEDDINGS = PROCESSED_DIR / "lyrics_mpnet_embeddings.parquet"  # összehasonlító kísérlet
CLAP_EMBEDDINGS = PROCESSED_DIR / "clap_embeddings.parquet"  # zenei alapmodellek (összehasonlítás)
CLAP_ZEROSHOT = PROCESSED_DIR / "clap_zeroshot.parquet"
MERT_EMBEDDINGS = PROCESSED_DIR / "mert_embeddings.parquet"
MIDI_FEATURES = PROCESSED_DIR / "midi_features.parquet"
AST_EMBEDDINGS = PROCESSED_DIR / "ast_embeddings.parquet"
AST_TAGS = PROCESSED_DIR / "ast_tags.parquet"
MELODIC_FEATURES = PROCESSED_DIR / "melodic_features.parquet"
WHISPER_TRANSCRIPTS = PROCESSED_DIR / "whisper_transcripts.parquet"
WHISPER_EMBEDDINGS = PROCESSED_DIR / "whisper_embeddings.parquet"
FEATURE_ANALYSIS_MD = REPORTS_DIR / "feature_analysis.md"
DROPPED_FEATURES_JSON = REPORTS_DIR / "dropped_features.json"
INVENTORY_MD = REPORTS_DIR / "data_inventory.md"
PROTOCOL_MD = REPORTS_DIR / "evaluation_protocol.md"
BASELINE_MD = REPORTS_DIR / "baseline_results.md"
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"
OWN_LABELS_CSV = OWN_DIR / "labels.csv"

# --- Reprodukálhatóság ---
SEED = 42
N_FOLDS = 5

# --- Audio ---
SAMPLE_RATE = 22_050
CLIP_SECONDS = 30.0
N_MFCC = 20
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
N_FRAMES = 1 + int(SAMPLE_RATE * CLIP_SECONDS) // HOP_LENGTH  # spektrogram szélessége
MEL_TOP_DB = 80.0

# --- Dalszöveg ---
LYRICS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LYRICS_MPNET_MODEL = "sentence-transformers/all-mpnet-base-v2"  # nagyobb (768 dim.), összehasonlításhoz
LYRICS_CHUNK_WORDS = 150  # a modell legfeljebb 256 tokent olvas egyszerre

# --- Előtanított hangmodell (csak a helyi gyorsítótárból) ---
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
MERT_MODEL = "m-a-p/MERT-v1-95M"  # zenei alapmodell, az AST mellett a hang ágon

# --- Címkék (MIREX 5 klaszter) ---
CLUSTERS = {
    1: "Magabiztos, szenvedélyes, lendületes",
    2: "Vidám, barátságos, játékos",
    3: "Melankolikus, keserédes, elgondolkodtató",
    4: "Humorosan könnyed, szeszélyes",
    5: "Agresszív, intenzív, feszült",
}
N_CLASSES = len(CLUSTERS)

MODALITIES = ("audio", "lyrics", "midi")
# Jellemzőkészletek: az "ast" is a hangból jön, egy előtanított modellből
# Több fájlból álló készletnél a jellemzők dalonként összefűződnek
FEATURE_FILES = {
    "audio": AUDIO_FEATURES, "lyrics": LYRICS_EMBEDDINGS, "midi": MIDI_FEATURES, "ast": AST_EMBEDDINGS,
    "melodic": MELODIC_FEATURES, "audio_melodic": (AUDIO_FEATURES, MELODIC_FEATURES),
    "lyrics_mpnet": LYRICS_MPNET_EMBEDDINGS,
    "clap": CLAP_EMBEDDINGS, "mert": MERT_EMBEDDINGS,
}
