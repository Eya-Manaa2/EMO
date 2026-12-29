"""Étapes 3 et 4 : modèle temporel léger (GRU ou Transformer) et fusions.

  * UniModel      : audio seul ou vidéo seule.
  * EarlyFusion   : fusion précoce. Les deux séquences (déjà ré-échantillonnées sur la même
                    grille temporelle) sont projetées puis concaténées pas à pas, et un seul
                    modèle temporel lit la séquence jointe.
  * LateFusion    : fusion tardive. Combinaison p = w·p_audio + (1-w)·p_video des probabilités
                    de deux UniModel entraînés séparément, w choisi sur la validation
                    (voir emo/train.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def resample_seq(x: torch.Tensor, n_steps: int, length: int | None = None) -> torch.Tensor:
    """(L, D) ou (B, L, D) -> (..., n_steps, D) par interpolation linéaire (différentiable)."""
    squeeze = x.dim() == 2
    if squeeze:
        x = x[None]
    if length is not None:
        x = x[:, :length]
    if x.shape[1] == 1:
        x = x.repeat(1, 2, 1)
    y = F.interpolate(x.transpose(1, 2).float(), size=n_steps, mode="linear", align_corners=True)
    y = y.transpose(1, 2)
    return y[0] if squeeze else y


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, h):
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return (w.unsqueeze(-1) * h).sum(1), w


class Backbone(nn.Module):
    def __init__(self, d_model, n_classes, kind="gru", n_layers=1, n_heads=4, dropout=0.3,
                 max_steps=256):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.rnn = nn.GRU(d_model, d_model // 2, num_layers=n_layers, batch_first=True,
                              bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        elif kind == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, max_steps, d_model))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout,
                                               batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, n_layers)
        else:
            raise ValueError(kind)
        self.pool = AttnPool(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)
        self.last_attn = None

    def forward(self, x):
        if self.kind == "gru":
            h, _ = self.rnn(x)
        else:
            h = self.tf(x + self.pos[:, : x.shape[1]])
        z, w = self.pool(h)
        self.last_attn = w.detach()
        return self.head(self.drop(z))


class Standardize(nn.Module):
    """Centrage-réduction par dimension avec les statistiques du jeu d'ENTRAÎNEMENT
    (buffers sauvegardés avec le modèle -> aucune fuite d'information du test)."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def set(self, x: torch.Tensor):  # x : (N, T, D)
        flat = x.reshape(-1, x.shape[-1]).float()
        self.mu.copy_(flat.mean(0))
        self.sd.copy_(flat.std(0).clamp_min(1e-6))

    def forward(self, x):
        return (x - self.mu) / self.sd


def _proj(d_in, d_out, dropout):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out), nn.GELU(), nn.Dropout(dropout))


class UniModel(nn.Module):
    def __init__(self, modality, d_in, n_classes, mcfg):
        super().__init__()
        self.modality = modality
        self.norm = Standardize(d_in)
        self.proj = _proj(d_in, mcfg["d_model"], mcfg["dropout"])
        self.backbone = Backbone(mcfg["d_model"], n_classes, mcfg["temporal"], mcfg["n_layers"],
                                 mcfg["n_heads"], mcfg["dropout"])

    def forward(self, batch):
        return self.backbone(self.proj(self.norm(batch[self.modality])))

    def set_norm(self, fs_audio, fs_video):
        self.norm.set(fs_audio if self.modality == "audio" else fs_video)


class EarlyFusion(nn.Module):
    modality = "fusion_early"

    def __init__(self, d_audio, d_video, n_classes, mcfg):
        super().__init__()
        d = mcfg["d_model"]
        self.norm_a, self.norm_v = Standardize(d_audio), Standardize(d_video)
        self.proj_a = _proj(d_audio, d // 2, mcfg["dropout"])
        self.proj_v = _proj(d_video, d // 2, mcfg["dropout"])
        self.p_drop = mcfg.get("modality_dropout", 0.0)
        self.backbone = Backbone(d, n_classes, mcfg["temporal"], mcfg["n_layers"],
                                 mcfg["n_heads"], mcfg["dropout"])

    def forward(self, batch):
        a = self.proj_a(self.norm_a(batch["audio"]))
        v = self.proj_v(self.norm_v(batch["video"]))
        if self.training and self.p_drop > 0:
            # masque une seule modalité par exemple : force le modèle à utiliser les deux
            B = a.shape[0]
            r = torch.rand(B, device=a.device)
            drop_a = (r < self.p_drop).float().view(B, 1, 1)
            drop_v = ((r >= self.p_drop) & (r < 2 * self.p_drop)).float().view(B, 1, 1)
            a, v = a * (1 - drop_a), v * (1 - drop_v)
        return self.backbone(torch.cat([a, v], dim=-1))

    def set_norm(self, fs_audio, fs_video):
        self.norm_a.set(fs_audio)
        self.norm_v.set(fs_video)


def late_fusion_probs(p_audio: torch.Tensor, p_video: torch.Tensor, w: float) -> torch.Tensor:
    return w * p_audio + (1 - w) * p_video
