"""Point d'entrée unique.

    python -m emo.cli <étape> --config configs/default.yaml [cle=valeur ...]

Étapes : index · preprocess · extract · cv · cross · interpret · report · all
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import load_config, run_dir, save_config

STEPS = ["index", "preprocess", "extract", "cv", "cross", "interpret", "report"]


def _datasets(cfg):
    out = ["ravdess"]
    if cfg["data"].get("cremad_root"):
        out.append("cremad")
    return out


def step_index(cfg):
    from .data.index import index_cremad, index_ravdess
    d = cfg["data"]
    out = run_dir(cfg)
    r = index_ravdess(d["ravdess_root"], d["classes"], d["ravdess_calm"], d["ravdess_intensity"])
    r.to_csv(out / "index_ravdess.csv", index=False)
    print(f"RAVDESS : {len(r)} clips, {r.actor.nunique()} acteurs\n{r.emotion.value_counts().to_string()}")
    if "cremad" in _datasets(cfg):
        c = index_cremad(d["cremad_root"], d["classes"], d.get("cremad_max_clips"))
        c.to_csv(out / "index_cremad.csv", index=False)
        print(f"CREMA-D : {len(c)} clips, {c.actor.nunique()} acteurs\n{c.emotion.value_counts().to_string()}")


def step_preprocess(cfg):
    from .preprocess.run import preprocess_index
    out = run_dir(cfg)
    for ds in _datasets(cfg):
        meta = pd.read_csv(out / f"index_{ds}.csv")
        qc = preprocess_index(meta, cfg["cache_dir"], cfg["preprocess"], cfg["num_workers"])
        qc.to_csv(out / f"preprocess_qc_{ds}.csv", index=False)
        bad = qc[~qc.ok]
        print(f"{ds} : {len(qc) - len(bad)}/{len(qc)} clips OK"
              + (f" ; taux moyen de détection de visage {qc.face_rate.mean():.2f}" if "face_rate" in qc else ""))
        if len(bad):
            print(bad.head(10).to_string())
        if len(bad) == len(qc):
            raise SystemExit(f"{ds} : aucun clip prétraité, vérifier ffmpeg et les chemins")


def step_extract(cfg):
    from .encoders.encoders import build_audio_encoder, build_video_encoder
    from .encoders.extract import extract_audio, extract_video, feature_file
    from .train import get_device
    out, dev, enc = run_dir(cfg), get_device(cfg["device"]), cfg["encoders"]
    aenc, venc = build_audio_encoder(enc), build_video_encoder(enc)
    for ds in _datasets(cfg):
        meta = pd.read_csv(out / f"index_{ds}.csv")
        qc_path = out / f"preprocess_qc_{ds}.csv"
        if qc_path.exists():
            qc = pd.read_csv(qc_path)
            meta = meta[meta.clip_id.isin(qc[qc.ok].clip_id)]
        extract_audio(meta, aenc, cfg["cache_dir"], feature_file(cfg["cache_dir"], ds, "audio", enc["audio"]),
                      dev, enc["batch_size"])
        extract_video(meta, venc, cfg["cache_dir"], feature_file(cfg["cache_dir"], ds, "video", enc["video"]),
                      dev, enc["batch_size"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="surcharges cle.sous_cle=valeur")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    save_config(cfg, run_dir(cfg) / "config_used.yaml")
    from . import experiments, report
    from .interpret.explain import run_interpret
    fns = {"index": step_index, "preprocess": step_preprocess, "extract": step_extract,
           "cv": experiments.run_cv, "cross": experiments.run_cross,
           "interpret": run_interpret, "report": report.make_report}
    for s in (STEPS if a.step == "all" else [a.step]):
        if s == "cross" and "cremad" not in _datasets(cfg):
            continue
        print(f"\n===== {s} =====")
        fns[s](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
