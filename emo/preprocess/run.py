"""Étape 1 : prétraitement de tous les clips d'un index (parallélisé, reprise possible)."""
from __future__ import annotations

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .audio import load_audio, log_mel, loudness_normalize
from .video import extract_faces, save_faces


def clip_paths(cache_dir, dataset: str, clip_id: str) -> dict[str, Path]:
    base = Path(cache_dir) / dataset
    return dict(audio=base / "audio" / f"{clip_id}.npz", faces=base / "faces" / f"{clip_id}.npz")


def _one(row: dict, cache_dir: str, p: dict) -> dict:
    paths = clip_paths(cache_dir, row["dataset"], row["clip_id"])
    info = dict(clip_id=row["clip_id"], ok=True, error="")
    try:
        if not paths["audio"].exists():
            wav = load_audio(row["audio_src"], p["sample_rate"], p["max_seconds"])
            if p.get("loudness_dbfs") is not None:
                wav = loudness_normalize(wav, p["loudness_dbfs"])
            mel = log_mel(wav, p["sample_rate"], p["n_mels"], p["win_ms"], p["hop_ms"])
            tmp = paths["audio"].with_name(paths["audio"].stem + ".tmp.npz")
            np.savez(tmp, wav=wav.astype(np.float16), mel=mel.astype(np.float16))
            tmp.replace(paths["audio"])  # écriture atomique : reprise sûre après interruption
        z = np.load(paths["audio"])
        info["duration"] = len(z["wav"]) / p["sample_rate"]
        if not paths["faces"].exists():
            crops, times, rate = extract_faces(row["video_src"], p["video_fps"], p["face_size"],
                                               p["face_margin"], p["max_seconds"])
            tmp = paths["faces"].with_name(paths["faces"].stem + ".tmp.npz")
            save_faces(tmp, crops, times, p["jpeg_quality"])
            tmp.replace(paths["faces"])
            info["face_rate"] = rate
        info["n_frames"] = len(np.load(paths["faces"])["times"])
    except Exception as e:  # noqa: BLE001 - on journalise et on continue
        info.update(ok=False, error=f"{type(e).__name__}: {e}")
    return info


def preprocess_index(meta: pd.DataFrame, cache_dir, p: dict, workers: int = 4) -> pd.DataFrame:
    for ds in meta.dataset.unique():
        for sub in ("audio", "faces"):
            (Path(cache_dir) / ds / sub).mkdir(parents=True, exist_ok=True)
    fn = partial(_one, cache_dir=str(cache_dir), p=dict(p))
    rows = meta.to_dict("records")
    if workers > 1:
        with Pool(workers) as pool:
            res = list(tqdm(pool.imap(fn, rows, chunksize=4), total=len(rows), desc="prétraitement"))
    else:
        res = [fn(r) for r in tqdm(rows, desc="prétraitement")]
    return pd.DataFrame(res)
