"""Étape 2 (suite) : extraction des séquences de vecteurs pour tous les clips -> un fichier .pt."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..preprocess.run import clip_paths
from ..preprocess.video import load_faces


SAVE_EVERY = 20  # lots (audio) ; ×10 clips (vidéo)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def feature_file(cache_dir, dataset: str, modality: str, encoder: str) -> Path:
    return Path(cache_dir) / dataset / f"feats_{modality}_{encoder}.pt"


def load_audio_input(cache_dir, dataset, clip_id, kind: str) -> torch.Tensor:
    z = np.load(clip_paths(cache_dir, dataset, clip_id)["audio"])
    return torch.from_numpy(z["mel" if kind == "mel" else "wav"].astype(np.float32))


def _pad_batch(xs: list[torch.Tensor]):
    n = torch.tensor([x.shape[0] for x in xs])
    out = torch.zeros((len(xs), int(n.max()), *xs[0].shape[1:]))
    for i, x in enumerate(xs):
        out[i, : x.shape[0]] = x
    return out, n


@torch.no_grad()
def extract_audio(meta: pd.DataFrame, encoder, cache_dir, out: Path, device, batch_size=16):
    encoder.eval().to(device)
    feats = torch.load(out) if out.exists() else {}
    todo = [r for r in meta.itertuples() if r.clip_id not in feats]
    for i in tqdm(range(0, len(todo), batch_size), desc=f"audio -> {out.name}"):
        rows = todo[i: i + batch_size]
        xs = [load_audio_input(cache_dir, r.dataset, r.clip_id, encoder.input_kind) for r in rows]
        x, n = _pad_batch(xs)
        seq, lengths = encoder(x.to(device), n.to(device))
        for r, s, L in zip(rows, seq.cpu(), lengths.cpu()):
            feats[r.clip_id] = s[: int(L)].half().clone()
        if (i // batch_size) % SAVE_EVERY == SAVE_EVERY - 1:   # reprise après déconnexion
            _atomic_save(feats, out)
    _atomic_save(feats, out)
    return feats


@torch.no_grad()
def extract_video(meta: pd.DataFrame, encoder, cache_dir, out: Path, device, batch_size=64):
    encoder.eval().to(device)
    feats = torch.load(out) if out.exists() else {}
    todo = [r for r in meta.itertuples() if r.clip_id not in feats]
    for n, r in enumerate(tqdm(todo, desc=f"vidéo -> {out.name}")):
        imgs = torch.from_numpy(load_faces(clip_paths(cache_dir, r.dataset, r.clip_id)["faces"]))
        chunks = [encoder(imgs[j: j + batch_size].to(device)).cpu()
                  for j in range(0, len(imgs), batch_size)]
        feats[r.clip_id] = torch.cat(chunks).half()
        if n % (SAVE_EVERY * 10) == SAVE_EVERY * 10 - 1:
            _atomic_save(feats, out)
    _atomic_save(feats, out)
    return feats
