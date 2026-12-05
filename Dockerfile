# Zenei hangulatfelismerő – webalkalmazás CPU-n (Hugging Face Spaces és helyi Docker).
# Helyben:  docker build -t mer-app . ; docker run -p 7860:7860 mer-app  →  http://localhost:7860
# A dataset nem kerül az image-be, csak a betanított modellek (models/) és az előtanított modellek.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# A Spaces 1000-es felhasználóval futtat
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/user/app/src \
    OMP_NUM_THREADS=2
WORKDIR /home/user/app

COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements-app.txt

# Előtanított modellek letöltése építéskor (AST, MERT, MiniLM, Whisper base); futáskor offline töltődnek.
# Csak a safetensors súlyok kellenek: az ONNX/OpenVINO/TF változatok és a dupla .bin nem.
# A MERT-nek csak .bin súlya van (és saját modellkódja), ezért azt külön töltjük le.
COPY --chown=user src/mer/config.py src/mer/config.py
RUN python -c "\
from huggingface_hub import snapshot_download; \
import importlib.util as u; s = u.spec_from_file_location('c', 'src/mer/config.py'); c = u.module_from_spec(s); s.loader.exec_module(c); \
skip = ['onnx/*', 'openvino/*', '*.onnx', 'tf_model*', 'flax_model*', 'rust_model*', '*.msgpack', '*.h5', 'pytorch_model.bin']; \
[snapshot_download(r, ignore_patterns=skip) for r in (c.AST_MODEL, c.LYRICS_MODEL, 'Systran/faster-whisper-base')]; snapshot_download(c.MERT_MODEL, ignore_patterns=['*.pt'])"

COPY --chown=user src src
COPY --chown=user app app
COPY --chown=user .streamlit .streamlit
COPY --chown=user models models
RUN mkdir -p data/feedback

ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app/streamlit_app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.maxUploadSize=100"]
