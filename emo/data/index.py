"""Construction des index (un CSV par corpus) : clip, acteur, genre, émotion, chemins.

RAVDESS  : 01-01-EE-II-SS-RR-AA.mp4  (modalité 01 = audio+vidéo, canal 01 = parole)
           émotion 01 neutral 02 calm 03 happy 04 sad 05 angry 06 fearful 07 disgust 08 surprised
           acteurs impairs = hommes, pairs = femmes.
CREMA-D  : AudioWAV/1001_DFA_ANG_XX.wav + VideoFlash/1001_DFA_ANG_XX.flv
           émotions ANG DIS FEA HAP NEU SAD ; genre dans VideoDemographics.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAVDESS_EMO = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry",
               6: "fearful", 7: "disgust", 8: "surprised"}
CREMAD_EMO = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry",
              "FEA": "fearful", "DIS": "disgust"}

COLUMNS = ["clip_id", "dataset", "actor", "gender", "emotion", "label",
           "intensity", "audio_src", "video_src"]


def index_ravdess(root: str | Path, classes: list[str], calm: str = "drop",
                  intensity: str = "all") -> pd.DataFrame:
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("01-01-*.mp4")):
        parts = p.stem.split("-")
        if len(parts) != 7:
            continue
        _, _, emo, inten, _stmt, _rep, actor = map(int, parts)
        e = RAVDESS_EMO[emo]
        if e == "calm" and calm == "neutral":
            e = "neutral"
        if e not in classes:
            continue
        if intensity == "normal" and inten != 1 or intensity == "strong" and inten != 2:
            continue
        rows.append(dict(clip_id=f"ravdess_{p.stem}", dataset="ravdess",
                         actor=f"R{actor:02d}", gender="M" if actor % 2 else "F",
                         emotion=e, label=classes.index(e),
                         intensity="normal" if inten == 1 else "strong",
                         audio_src=str(p), video_src=str(p)))
    if not rows:
        raise FileNotFoundError(f"Aucun fichier 01-01-*.mp4 trouvé sous {root}. "
                                "Voir scripts/download_ravdess.sh")
    return pd.DataFrame(rows, columns=COLUMNS)


def index_cremad(root: str | Path, classes: list[str], max_clips: int | None = None,
                 seed: int = 0) -> pd.DataFrame:
    root = Path(root)
    demo_path = root / "VideoDemographics.csv"
    demo = pd.read_csv(demo_path) if demo_path.exists() else None
    sex = {}
    if demo is not None:
        sex = {int(a): ("M" if str(s).lower().startswith("m") else "F")
               for a, s in zip(demo["ActorID"], demo["Sex"])}
    rows = []
    for wav in sorted((root / "AudioWAV").glob("*.wav")):
        actor, _sent, emo, level = wav.stem.split("_")
        e = CREMAD_EMO.get(emo)
        if e is None or e not in classes:
            continue
        flv = root / "VideoFlash" / f"{wav.stem}.flv"
        if not flv.exists():
            alt = root / "VideoMP4" / f"{wav.stem}.mp4"
            if not alt.exists():
                continue
            flv = alt
        rows.append(dict(clip_id=f"cremad_{wav.stem}", dataset="cremad",
                         actor=f"C{actor}", gender=sex.get(int(actor), "?"),
                         emotion=e, label=classes.index(e), intensity=level,
                         audio_src=str(wav), video_src=str(flv)))
    if not rows:
        raise FileNotFoundError(f"Aucun AudioWAV/*.wav trouvé sous {root}. "
                                "Voir scripts/download_cremad.sh")
    df = pd.DataFrame(rows, columns=COLUMNS)
    if max_clips and len(df) > max_clips:
        # sous-échantillon stratifié par acteur pour garder tous les locuteurs
        df = (df.groupby("actor").sample(frac=max_clips / len(df), random_state=seed)
                .reset_index(drop=True))
    return df
