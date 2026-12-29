"""Étape 2 : encodeurs pré-entraînés (gelés) qui transforment un clip en séquence de vecteurs.

Audio
  * ast      : Audio Spectrogram Transformer (AudioSet). Entrée = log-Mel 128 bandes.
               On garde les jetons de patchs, moyennés sur l'axe fréquence -> 1 vecteur / 100 ms.
  * wav2vec2 : wav2vec 2.0 base. Entrée = forme d'onde. Moyenne des couches, regroupée à 10 Hz.
  * random   : projection aléatoire fixe du log-Mel (tests hors-ligne uniquement).
Vidéo
  * resnet50 / resnet18 : torchvision, poids ImageNet, sur chaque visage recadré.
  * random   : petit CNN aléatoire fixe (tests hors-ligne uniquement).

Tous les encodeurs sont des nn.Module différentiables : l'interprétabilité (Grad-CAM,
occlusion de bandes Mel) réutilise exactement la même chaîne que l'extraction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..preprocess.audio import AST_MEAN, AST_STD

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- audio
class ASTEncoder(nn.Module):
    input_kind = "mel"
    rate_hz = 10.0
    max_frames = 1024
    pad_value = (0.0 - AST_MEAN) / (2 * AST_STD)

    def __init__(self, name: str):
        super().__init__()
        from transformers import ASTModel
        self.model = ASTModel.from_pretrained(name)
        cfg = self.model.config
        self.f_dim = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
        self.t_dim = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        self.stride = cfg.time_stride
        self.dim = cfg.hidden_size

    def forward(self, mel: torch.Tensor, n_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mel (B, T, 128) -> (B, L, D), longueurs valides (B,)"""
        B, T, _ = mel.shape
        valid = torch.arange(T, device=mel.device)[None, :, None] < n_frames[:, None, None]
        mel = torch.where(valid, mel, torch.full_like(mel, self.pad_value))  # même remplissage que HF
        if T < self.max_frames:
            mel = F.pad(mel, (0, 0, 0, self.max_frames - T), value=self.pad_value)
        mel = mel[:, : self.max_frames]
        hs = self.model(input_values=mel).last_hidden_state[:, 2:]   # retire CLS + distill
        seq = hs.reshape(B, self.f_dim, self.t_dim, -1).mean(1)       # (B, t_dim, D)
        lengths = torch.clamp((n_frames.clamp(max=self.max_frames) + self.stride - 1) // self.stride,
                              1, self.t_dim)
        return seq, lengths


class Wav2Vec2Encoder(nn.Module):
    input_kind = "wav"

    def __init__(self, name: str, rate_hz: float = 10):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.model = Wav2Vec2Model.from_pretrained(name)
        self.rate_hz = rate_hz
        self.pool = max(1, int(round(50 / rate_hz)))  # wav2vec2 : 50 trames / s
        self.dim = self.model.config.hidden_size

    def forward(self, wav: torch.Tensor, n_samples: torch.Tensor):
        mask = (torch.arange(wav.shape[1], device=wav.device)[None] < n_samples[:, None]).float()
        mu = (wav * mask).sum(1, keepdim=True) / n_samples[:, None]
        var = (((wav - mu) * mask) ** 2).sum(1, keepdim=True) / n_samples[:, None]
        wav = (wav - mu) / torch.sqrt(var + 1e-7) * mask
        out = self.model(wav, attention_mask=mask.long(), output_hidden_states=True)
        hs = torch.stack(out.hidden_states[1:], 0).mean(0)             # moyenne des couches
        seq = F.avg_pool1d(hs.transpose(1, 2), self.pool, self.pool, ceil_mode=True).transpose(1, 2)
        lengths = torch.clamp(n_samples // (320 * self.pool), 1, seq.shape[1])
        return seq, lengths


class RandomAudioEncoder(nn.Module):
    """Pour les tests sans réseau : projection fixe du log-Mel, regroupée à 10 Hz."""
    input_kind = "mel"
    rate_hz = 10.0

    def __init__(self, n_mels: int = 128, dim: int = 64):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.proj = nn.Parameter(torch.randn(n_mels, dim, generator=g) / n_mels ** 0.5,
                                 requires_grad=False)
        self.dim = dim

    def forward(self, mel, n_frames):
        x = torch.tanh(mel @ self.proj)
        seq = F.avg_pool1d(x.transpose(1, 2), 10, 10, ceil_mode=True).transpose(1, 2)
        return seq, torch.clamp((n_frames + 9) // 10, 1, seq.shape[1])


# ----------------------------------------------------------------------------- vidéo
class ResNetEncoder(nn.Module):
    def __init__(self, arch: str = "resnet50"):
        super().__init__()
        import torchvision
        weights = {"resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
                   "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1}[arch]
        net = getattr(torchvision.models, arch)(weights=weights)
        self.features = nn.Sequential(*list(net.children())[:-2])   # jusqu'à layer4
        self.target_layer = self.features[-1]                       # pour Grad-CAM
        self.dim = net.fc.in_features

    def forward(self, imgs_uint8: torch.Tensor) -> torch.Tensor:
        """(N, H, W, 3) uint8 -> (N, D)"""
        x = imgs_uint8.permute(0, 3, 1, 2).float() / 255.0
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        return self.features(x).mean((2, 3))


class RandomVideoEncoder(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5, 4, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, dim, 3, 2, 1), nn.ReLU())
        for p in self.parameters():
            p.requires_grad_(False)
        self.target_layer = self.features[-2]
        self.dim = dim

    def forward(self, imgs_uint8):
        x = imgs_uint8.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        return self.features(x).mean((2, 3))


def build_audio_encoder(enc_cfg) -> nn.Module:
    kind = enc_cfg["audio"]
    if kind == "ast":
        return ASTEncoder(enc_cfg["audio_ast_name"])
    if kind == "wav2vec2":
        return Wav2Vec2Encoder(enc_cfg["audio_w2v_name"], enc_cfg.get("audio_rate_hz", 10))
    if kind == "random":
        return RandomAudioEncoder()
    raise ValueError(kind)


def build_video_encoder(enc_cfg) -> nn.Module:
    kind = enc_cfg["video"]
    if kind in ("resnet50", "resnet18"):
        return ResNetEncoder(kind)
    if kind == "random":
        return RandomVideoEncoder()
    raise ValueError(kind)
