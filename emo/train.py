"""Entraînement des modèles temporels sur les vecteurs pré-extraits."""
from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .encoders.extract import feature_file
from .models.temporal import EarlyFusion, UniModel, resample_seq


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FeatureSet:
    """Séquences audio/vidéo d'un corpus, ré-échantillonnées sur n_steps pas, alignées sur `meta`."""

    def __init__(self, meta: pd.DataFrame, cfg, dataset: str):
        enc = cfg["encoders"]
        fa = torch.load(feature_file(cfg["cache_dir"], dataset, "audio", enc["audio"]))
        fv = torch.load(feature_file(cfg["cache_dir"], dataset, "video", enc["video"]))
        keep = meta.clip_id.isin(fa.keys()) & meta.clip_id.isin(fv.keys())
        if (~keep).any():
            print(f"[{dataset}] {int((~keep).sum())} clips sans vecteurs (prétraitement en échec) ignorés")
        self.meta = meta[keep].reset_index(drop=True)
        n = cfg["model"]["n_steps"]
        self.audio = torch.stack([resample_seq(fa[c].float(), n) for c in self.meta.clip_id])
        self.video = torch.stack([resample_seq(fv[c].float(), n) for c in self.meta.clip_id])
        self.y = torch.tensor(self.meta.label.to_numpy(), dtype=torch.long)

    def idx(self, actors) -> np.ndarray:
        return np.flatnonzero(self.meta.actor.isin(list(actors)).values)

    def batch(self, idx, device):
        idx = torch.as_tensor(idx)
        return dict(audio=self.audio[idx].to(device), video=self.video[idx].to(device)), self.y[idx].to(device)


def build_model(kind: str, fs: FeatureSet, n_classes: int, mcfg) -> torch.nn.Module:
    if kind == "audio":
        return UniModel("audio", fs.audio.shape[-1], n_classes, mcfg)
    if kind == "video":
        return UniModel("video", fs.video.shape[-1], n_classes, mcfg)
    if kind == "fusion_early":
        return EarlyFusion(fs.audio.shape[-1], fs.video.shape[-1], n_classes, mcfg)
    raise ValueError(kind)


@torch.no_grad()
def predict_logits(model, fs: FeatureSet, idx, device, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x, _ = fs.batch(idx[i: i + bs], device)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 0))


def fit(model, fs: FeatureSet, tr_idx, va_idx, tcfg, device, seed: int, log=None):
    """AdamW + early stopping sur la NLL de validation. Renvoie le meilleur modèle."""
    set_seed(seed)
    t = torch.as_tensor(tr_idx)
    model.set_norm(fs.audio[t], fs.video[t])   # statistiques du TRAIN uniquement
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["epochs"])
    rng = np.random.default_rng(seed)
    best, best_loss, wait = None, float("inf"), 0
    yv = fs.y[torch.as_tensor(va_idx)].numpy()
    for ep in range(tcfg["epochs"]):
        model.train()
        perm = rng.permutation(tr_idx)
        for i in range(0, len(perm), tcfg["batch_size"]):
            x, y = fs.batch(perm[i: i + tcfg["batch_size"]], device)
            loss = F.cross_entropy(model(x), y, label_smoothing=tcfg.get("label_smoothing", 0.0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        zv = predict_logits(model, fs, va_idx, device)
        vloss = float(F.cross_entropy(torch.as_tensor(zv), torch.as_tensor(yv)))
        if vloss < best_loss - 1e-4:
            best_loss, best, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= tcfg["patience"]:
                break
    model.load_state_dict(best)
    if log is not None:
        log.update(best_val_nll=best_loss, epochs_run=ep + 1)
    return model
