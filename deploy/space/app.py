"""Hugging Face Space indító: a Gradio SDK ezt a fájlt futtatja.

A Docker Space fizetős, ezért a Gradio SDK-s Space-ben indítjuk el a saját
Streamlit appunkat. A Space a 7860-as portot teszi elérhetővé, ide indul a Streamlit.
1. az előtanított modellek letöltése a gyorsítótárba (első indításkor 1–2 perc);
2. a Streamlit app indítása offline módban (a modellek már helyben vannak).
"""

import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from mer import config  # noqa: E402

for repo in (config.AST_MODEL, config.MERT_MODEL, config.LYRICS_MODEL, "Systran/faster-whisper-base"):
    print(f"Modell letöltése: {repo}", flush=True)
    # csak a PyTorch/CTranslate2 súlyok kellenek, az ONNX/OpenVINO/TF változatok nem
    snapshot_download(repo, ignore_patterns=["onnx/*", "openvino/*", "*.onnx", "tf_model*", "flax_model*", "rust_model*", "*.msgpack", "*.h5"])

env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="2")
try:
    (ROOT / "data" / "feedback").mkdir(parents=True, exist_ok=True)
except OSError:
    print("A data/feedback mappa nem hozható létre – a visszajelzések nem mentődnek", flush=True)
args = [
    sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
    "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true",
    "--server.enableXsrfProtection=false", "--server.maxUploadSize=100",
    "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
]
print("Streamlit indítása a 7860-as porton", flush=True)
os.execve(sys.executable, args, env)
