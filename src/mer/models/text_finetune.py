"""A MiniLM szövegmodell finomhangolása a klaszterekre.

Az F3-ban a modellt csak használtuk (rögzített embedding + klasszikus modell).
Itt a modell súlyai is tanulnak: a mondat-embedding fölé egy lineáris réteg
kerül, és a teljes háló kis tanulási rátával tovább tanul a mi címkéinken.

A hosszú dalszöveg darabokra bomlik (`split_chunks`). Tanításkor minden darab
a dal címkéjét kapja, jósláskor a darabok valószínűségeinek átlaga a dal
eredménye. A beállítások rögzítettek, nem a teszten választottuk őket.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from mer import config
from mer.features import lyrics

EPOCHS = 4
BATCH_SIZE = 16
ENCODER_LR = 2e-5
HEAD_LR = 1e-3
WEIGHT_DECAY = 0.01


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LyricsClassifier(nn.Module):
    def __init__(self, n_classes: int = config.N_CLASSES):
        super().__init__()
        self.encoder = lyrics.load_encoder()
        self.head = nn.Linear(self.encoder.get_sentence_embedding_dimension(), n_classes)

    def forward(self, texts: list[str]) -> torch.Tensor:
        tokenize = getattr(self.encoder, "preprocess", self.encoder.tokenize)
        features = tokenize(texts)
        device = self.head.weight.device
        features = {k: v.to(device) for k, v in features.items() if isinstance(v, torch.Tensor)}
        return self.head(self.encoder(features)["sentence_embedding"])


def _chunks(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Darabok és hogy melyik dalhoz tartoznak."""
    pieces, owner = [], []
    for i, text in enumerate(texts):
        for chunk in lyrics.split_chunks(lyrics.clean_lyrics(text)):
            pieces.append(chunk)
            owner.append(i)
    return pieces, np.array(owner)


def fit(texts: list[str], y: np.ndarray, seed: int = config.SEED) -> LyricsClassifier:
    """`y`: 0–4 címkék dalonként."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    pieces, owner = _chunks(texts)
    target = torch.as_tensor(y[owner], device=device)
    weight = compute_class_weight("balanced", classes=np.arange(config.N_CLASSES), y=y)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weight, dtype=torch.float32, device=device))

    model = LyricsClassifier().to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": model.head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    model.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(pieces))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(model([pieces[i] for i in batch]), target[batch])
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_proba(model: LyricsClassifier, texts: list[str]) -> np.ndarray:
    model.eval()
    pieces, owner = _chunks(texts)
    probs = []
    for start in range(0, len(pieces), 64):
        probs.append(torch.softmax(model(pieces[start:start + 64]), dim=1).cpu().numpy())
    probs = np.vstack(probs)
    return np.vstack([probs[owner == i].mean(axis=0) for i in range(len(texts))])
