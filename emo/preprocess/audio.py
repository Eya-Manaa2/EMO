"""Prétraitement audio : extraction (ffmpeg) en mono 16 kHz puis log-Mel.

Le log-Mel suit la recette Kaldi « fbank » utilisée par AST (fenêtre de Povey 25 ms,
pas de 10 ms, pré-accentuation 0.97, 128 bandes) puis la normalisation d'AST
(moyenne -4.27, écart-type 4.57). Implémenté en numpy pour ne dépendre de rien d'autre.
"""
from __future__ import annotations

import subprocess

import numpy as np

AST_MEAN, AST_STD = -4.2677393, 4.5689974


def load_audio(path: str, sr: int = 16000, max_seconds: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr)]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    wav = np.frombuffer(raw, dtype=np.float32).copy()
    if wav.size == 0:
        raise RuntimeError(f"audio vide : {path}")
    return wav


def loudness_normalize(wav: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    """Ramène le clip à un niveau RMS cible. Indispensable en cross-corpus : CREMA-D est
    enregistré ~4× plus fort que RAVDESS, et sans cela le modèle audio confond volume et émotion."""
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return wav
    out = wav * (10 ** (target_dbfs / 20) / rms)
    peak = float(np.abs(out).max())
    return (out / peak * 0.99 if peak > 0.99 else out).astype(np.float32)


def _hz_to_mel(f):
    return 1127.0 * np.log1p(np.asarray(f) / 700.0)


def mel_filterbank(n_mels: int, n_fft: int, sr: int, fmin: float = 20.0,
                   fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    n_bins = n_fft // 2 + 1
    fft_mel = _hz_to_mel(np.linspace(0, sr / 2, n_bins))
    edges = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (fft_mel - lo) / (ce - lo)
        down = (hi - fft_mel) / (hi - ce)
        fb[m] = np.maximum(0, np.minimum(up, down))
    return fb


def log_mel(wav: np.ndarray, sr: int = 16000, n_mels: int = 128, win_ms: float = 25,
            hop_ms: float = 10, normalize: bool = True) -> np.ndarray:
    """Renvoie un tableau (T, n_mels) float32."""
    win = int(sr * win_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    n_fft = 1 << (win - 1).bit_length()
    if len(wav) < win:
        wav = np.pad(wav, (0, win - len(wav)))
    n_frames = 1 + (len(wav) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = wav[idx].astype(np.float64) * 32768.0          # échelle int16 comme Kaldi
    frames -= frames.mean(axis=1, keepdims=True)              # retrait composante continue
    frames[:, 1:] -= 0.97 * frames[:, :-1]                    # pré-accentuation
    frames[:, 0] *= 1 - 0.97
    povey = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / (win - 1)), 0.85)
    spec = np.abs(np.fft.rfft(frames * povey, n=n_fft)) ** 2
    mel = spec @ mel_filterbank(n_mels, n_fft, sr).T
    feats = np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)
    if normalize:
        feats = (feats - AST_MEAN) / (2 * AST_STD)            # normalisation AST
    return feats
