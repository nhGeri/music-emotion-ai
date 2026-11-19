"""F8: 2D CNN a log-Mel spektrogramon.

A kis adat miatt:
- tanításkor véletlen 10 s-os kivágás, csak a klip valódi részéből (padding nélkül)
- SpecAugment: véletlen idő- és frekvenciasáv kitakarása
- jósláskor 5 s-onként léptetett 10 s-os ablakok valószínűségeinek átlaga
- a legjobb epochot a tanító adatból leválasztott validációs csoportokon választjuk
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from mer import config

CROP_FRAMES = int(10 * config.SAMPLE_RATE / config.HOP_LENGTH)  # 10 s
HOP_FRAMES = CROP_FRAMES // 2
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
VALIDATION_SHARE = 0.15


def real_frames(duration: float) -> int:
    """A spektrogram nem paddelt része keretekben."""
    frames = 1 + int(duration * config.SAMPLE_RATE) // config.HOP_LENGTH
    return int(min(max(frames, CROP_FRAMES), config.N_FRAMES))


def normalise(mel: np.ndarray) -> np.ndarray:
    """−80…0 dB → kb. −1…1."""
    return (mel.astype(np.float32) + config.MEL_TOP_DB / 2) / (config.MEL_TOP_DB / 2)


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class MelCNN(nn.Module):
    def __init__(self, n_classes: int = config.N_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 64), _block(64, 128))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, mel, idő)
        h = self.features(x[:, None])
        return self.head(h.mean(dim=(2, 3)))  # globális átlag: független a kivágás hosszától


def _spec_augment(batch: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    batch = batch.clone()
    n_mels, n_frames = batch.shape[1:]
    for item in batch:
        f = rng.integers(0, 16)
        f0 = rng.integers(0, n_mels - f)
        item[f0:f0 + f, :] = 0
        t = rng.integers(0, 40)
        t0 = rng.integers(0, n_frames - t)
        item[:, t0:t0 + t] = 0
    return batch


def _random_crops(mels: list[np.ndarray], lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    starts = [rng.integers(0, n - CROP_FRAMES + 1) for n in lengths]
    return np.stack([m[:, s:s + CROP_FRAMES] for m, s in zip(mels, starts)])


def _windows(mel: np.ndarray, length: int) -> np.ndarray:
    starts = range(0, length - CROP_FRAMES + 1, HOP_FRAMES)
    return np.stack([mel[:, s:s + CROP_FRAMES] for s in starts])


@torch.no_grad()
def predict_proba(model: MelCNN, mels: list[np.ndarray], lengths: np.ndarray) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = []
    for mel, length in zip(mels, lengths):
        windows = torch.as_tensor(_windows(mel, length), device=device)
        out.append(torch.softmax(model(windows), dim=1).mean(dim=0).cpu().numpy())
    return np.vstack(out)


def _validation_split(groups: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Logikai maszk: mely dalok kerülnek validációra. Egész csoportok mennek."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = round(1 / VALIDATION_SHARE)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, val = next(splitter.split(np.zeros(len(y)), y, groups))
    mask = np.zeros(len(y), dtype=bool)
    mask[val] = True
    return mask


def fit(
    mels: list[np.ndarray], lengths: np.ndarray, y: np.ndarray, groups: np.ndarray,
    seed: int = config.SEED, log=None,
) -> tuple[MelCNN, dict]:
    """Tanítás a legjobb validációs macro-F1-es epoch súlyaival.
    Az `info["history"]` epochonként a tanító veszteséget és a validációs macro-F1-et tartalmazza."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = _validation_split(groups, y, seed)
    train_idx = np.where(~val)[0]

    weight = compute_class_weight("balanced", classes=np.arange(config.N_CLASSES), y=y[~val])
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weight, dtype=torch.float32, device=device))
    model = MelCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    target = torch.as_tensor(y, device=device)

    best = {"f1": -1.0, "epoch": -1, "state": None}
    history = []
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            x = torch.as_tensor(_random_crops([mels[i] for i in batch], lengths[batch], rng))
            x = _spec_augment(x, rng).to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), target[batch])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        val_idx = np.where(val)[0]
        proba = predict_proba(model, [mels[i] for i in val_idx], lengths[val_idx])
        f1 = f1_score(y[val_idx], proba.argmax(axis=1), average="macro")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": float(f1)})
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if log:
            log(f"  epoch {epoch:2d} val macro-F1 {f1:.3f}")
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "val_f1": round(best["f1"], 3), "history": history}
