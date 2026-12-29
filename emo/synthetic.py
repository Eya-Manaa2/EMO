"""Faux corpus au format RAVDESS / CREMA-D pour tester toute la chaîne sans télécharger les données.

Chaque émotion = une fréquence de voix et une forme de bouche ; le genre décale la hauteur.
Le signal est bruité pour que le problème ne soit pas trivial. Ces données ne servent qu'à
vérifier que le code tourne ; aucun résultat scientifique ne doit en être tiré.

    python -m emo.synthetic --out data/synthetic --ravdess-actors 8 --cremad-actors 6
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

EMOS = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
RAV_CODE = {"neutral": 1, "happy": 3, "sad": 4, "angry": 5, "fearful": 6, "disgust": 7}
CRE_CODE = {"neutral": "NEU", "happy": "HAP", "sad": "SAD", "angry": "ANG", "fearful": "FEA", "disgust": "DIS"}


def _clip(path_video: Path, emo: str, male: bool, rng, seconds=2.0, fps=15, sr=16000, flv=False):
    k = EMOS.index(emo)
    t = np.arange(int(seconds * sr)) / sr
    f0 = (110 if male else 200) * (1 + 0.12 * k) * rng.uniform(0.95, 1.05)
    wav = 0.3 * np.sin(2 * np.pi * f0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * (1 + k) * t / seconds))
    wav += 0.15 * rng.standard_normal(len(t))
    with tempfile.TemporaryDirectory() as td:
        wpath, vpath = Path(td) / "a.wav", Path(td) / "v.avi"
        import soundfile as sf
        sf.write(wpath, wav.astype(np.float32), sr)
        vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
        for i in range(int(seconds * fps)):
            img = np.full((240, 320, 3), 60, np.uint8)
            cx, cy = 160 + int(rng.integers(-6, 7)), 120
            cv2.ellipse(img, (cx, cy), (55, 75), 0, 0, 360, (150, 170, 200), -1)
            cv2.circle(img, (cx - 20, cy - 20), 6, (30, 30, 30), -1)
            cv2.circle(img, (cx + 20, cy - 20), 6, (30, 30, 30), -1)
            curve = int((k - 2.5) * 6 * (1 + 0.3 * np.sin(i / 3)))
            cv2.ellipse(img, (cx, cy + 35), (22, abs(curve) + 2), 0, 0 if curve > 0 else 180,
                        180 if curve > 0 else 360, (40, 40, 120), 3)
            noise = rng.integers(0, 40, img.shape, dtype=np.uint8)
            vw.write(cv2.add(img, noise))
        vw.release()
        args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(vpath)]
        if path_video.suffix == ".wav":
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wpath), str(path_video)], check=True)
            return
        args += ["-i", str(wpath), "-shortest"]
        if flv:
            args += ["-an", "-c:v", "flv"]
        else:
            args += ["-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac"]
        subprocess.run(args + [str(path_video)], check=True)


def make(out: Path, n_rav: int, n_cre: int, reps: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for a in range(1, n_rav + 1):
        d = out / "RAVDESS" / f"Actor_{a:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for emo in EMOS:
            for r in range(1, reps + 1):
                inten = 1 if emo == "neutral" else 1 + (r % 2)
                name = f"01-01-{RAV_CODE[emo]:02d}-{inten:02d}-01-{r:02d}-{a:02d}.mp4"
                _clip(d / name, emo, a % 2 == 1, rng)
    root = out / "CREMA-D"
    (root / "AudioWAV").mkdir(parents=True, exist_ok=True)
    (root / "VideoFlash").mkdir(parents=True, exist_ok=True)
    demo = []
    for i in range(n_cre):
        actor = 1001 + i
        male = i % 2 == 0
        demo.append(dict(ActorID=actor, Age=30, Sex="Male" if male else "Female", Race="NA", Ethnicity="NA"))
        for emo in EMOS:
            for s, sent in enumerate(["DFA", "IEO", "TIE"][:reps]):
                stem = f"{actor}_{sent}_{CRE_CODE[emo]}_XX"
                sub = np.random.default_rng(seed + actor * 100 + s)
                _clip(root / "AudioWAV" / f"{stem}.wav", emo, male, sub)
                _clip(root / "VideoFlash" / f"{stem}.flv", emo, male, np.random.default_rng(seed + actor * 100 + s),
                      flv=True)
    pd.DataFrame(demo).to_csv(root / "VideoDemographics.csv", index=False)
    print(f"corpus synthétique écrit dans {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--ravdess-actors", type=int, default=8)
    ap.add_argument("--cremad-actors", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    make(Path(a.out), a.ravdess_actors, a.cremad_actors, a.reps)
