"""Protocoles d'évaluation.

* `run_cv`    : RAVDESS, validation croisée PAR ACTEUR (K folds × graines). Chaque acteur est
                testé exactement une fois par graine, par un modèle qui ne l'a jamais vu.
* `run_cross` : entraînement sur RAVDESS (tous les acteurs sauf la validation),
                test sur CREMA-D (autres acteurs, autre studio, autres phrases).

Pour chaque run on entraîne audio / vidéo / fusion précoce, on construit la fusion tardive,
on ajuste une température par modèle sur la validation, et on enregistre les probabilités
brutes ET calibrées de chaque clip de test -> predictions.csv.gz. Toutes les tables et figures
sont ensuite recalculées à partir de ce fichier (emo/report.py).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from .calibration import fit_temperature, probs_to_logits
from .config import run_dir, save_config
from .data.splits import actor_folds, assert_no_leakage, train_val_split
from .metrics import nll, softmax
from .models.temporal import late_fusion_probs
from .train import FeatureSet, build_model, fit, get_device, predict_logits

NEURAL = ["audio", "video", "fusion_early"]
MODELS = NEURAL + ["fusion_late"]


def _pred_rows(meta, idx, probs_raw, probs_cal, **tags):
    sub = meta.iloc[idx][["clip_id", "dataset", "actor", "gender", "emotion", "label"]].copy()
    C = probs_raw.shape[1]
    for k in range(C):
        sub[f"p{k}"] = probs_raw[:, k].astype(np.float32)
    for k in range(C):
        sub[f"q{k}"] = probs_cal[:, k].astype(np.float32)
    for t, v in tags.items():
        sub[t] = v
    return sub


def run_split(cfg, fs_train: FeatureSet, split: dict, seed: int, eval_sets, ckpt_prefix):
    """Version reprenable : chaque split terminé est mis en cache (parts/) et n'est pas refait."""
    part = ckpt_prefix.parent.parent / "parts" / f"{ckpt_prefix.name}"
    if part.with_suffix(".csv.gz").exists() and part.with_suffix(".json").exists():
        return pd.read_csv(part.with_suffix(".csv.gz")), json.loads(part.with_suffix(".json").read_text())
    preds, info = _run_split(cfg, fs_train, split, seed, eval_sets, ckpt_prefix)
    part.parent.mkdir(exist_ok=True)
    preds.to_csv(part.with_suffix(".csv.gz"), index=False)
    part.with_suffix(".json").write_text(json.dumps(info))
    return preds, info


def _run_split(cfg, fs_train: FeatureSet, split: dict, seed: int, eval_sets, ckpt_prefix):
    """Entraîne les 3 modèles neuronaux + fusion tardive sur un split ; renvoie prédictions + infos."""
    assert_no_leakage(split)
    device = get_device(cfg["device"])
    C = len(cfg["data"]["classes"])
    tr, va = fs_train.idx(split["train"]), fs_train.idx(split["val"])
    yv = fs_train.y[torch.as_tensor(va)].numpy()
    info = dict(seed=seed, fold=split["fold"], n_train=len(tr), n_val=len(va),
                val_actors=",".join(split["val"]), test_actors=",".join(split["test"]))
    val_logits, eval_logits = {}, {name: {} for name, _, _ in eval_sets}
    for kind in NEURAL:
        log = {}
        model = build_model(kind, fs_train, C, cfg["model"])
        model = fit(model, fs_train, tr, va, cfg["train"], device, seed, log)
        torch.save(model.state_dict(), f"{ckpt_prefix}_{kind}.pt")
        val_logits[kind] = predict_logits(model, fs_train, va, device)
        for name, fs, idx in eval_sets:
            eval_logits[name][kind] = predict_logits(model, fs, idx, device)
        info.update({f"{kind}_{k}": v for k, v in log.items()})

    # --- fusion tardive : poids w choisi sur la validation (NLL)
    pa, pv = softmax(val_logits["audio"]), softmax(val_logits["video"])
    grid = np.linspace(0, 1, cfg["eval"]["late_fusion_grid"])
    w = float(grid[np.argmin([nll(late_fusion_probs(pa, pv, g), yv) for g in grid])])
    info["late_w_audio"] = w
    val_logits["fusion_late"] = probs_to_logits(late_fusion_probs(pa, pv, w))
    for name in eval_logits:
        L = eval_logits[name]
        L["fusion_late"] = probs_to_logits(late_fusion_probs(softmax(L["audio"]), softmax(L["video"]), w))

    # --- temperature scaling (appris sur la validation uniquement)
    rows = []
    for kind in MODELS:
        T = fit_temperature(val_logits[kind], yv)
        info[f"{kind}_T"] = T
        for name, fs, idx in eval_sets:
            z = eval_logits[name][kind]
            rows.append(_pred_rows(fs.meta, idx, softmax(z), softmax(z, T), model=kind,
                                   seed=seed, fold=split["fold"], eval_set=name, T=T))
    return pd.concat(rows, ignore_index=True), info


def _load_meta(cfg, dataset):
    return pd.read_csv(run_dir(cfg) / f"index_{dataset}.csv")


def run_cv(cfg):
    out = run_dir(cfg)
    (out / "checkpoints").mkdir(exist_ok=True)
    save_config(cfg, out / "config_used.yaml")
    fs = FeatureSet(_load_meta(cfg, "ravdess"), cfg, "ravdess")
    preds, infos = [], []
    for seed in cfg["seeds"]:
        for split in actor_folds(fs.meta, cfg["eval"]["n_folds"], cfg["eval"]["n_val_actors"], seed):
            t0 = time.time()
            p, info = run_split(cfg, fs, split, seed, [("ravdess_cv", fs, fs.idx(split["test"]))],
                                out / "checkpoints" / f"cv_s{seed}_f{split['fold']}")
            info.setdefault("seconds", round(time.time() - t0, 1))
            print(json.dumps({k: info[k] for k in ("seed", "fold", "late_w_audio", "seconds")}))
            preds.append(p)
            infos.append(info)
    pd.concat(preds).to_csv(out / "predictions_cv.csv.gz", index=False)
    pd.DataFrame(infos).to_csv(out / "runs_cv.csv", index=False)


def run_cross(cfg):
    out = run_dir(cfg)
    (out / "checkpoints").mkdir(exist_ok=True)
    save_config(cfg, out / "config_used.yaml")
    fs_r = FeatureSet(_load_meta(cfg, "ravdess"), cfg, "ravdess")
    fs_c = FeatureSet(_load_meta(cfg, "cremad"), cfg, "cremad")
    assert not set(fs_r.meta.actor) & set(fs_c.meta.actor)
    if cfg["eval"].get("target_standardize"):
        # Adaptation NON supervisée (aucune étiquette CREMA-D utilisée) : on aligne moyenne et
        # écart-type de chaque dimension des vecteurs CREMA-D sur ceux de RAVDESS.
        for mod in ("audio", "video"):
            src, tgt = getattr(fs_r, mod), getattr(fs_c, mod)
            ms, ss = src.mean((0, 1)), src.std((0, 1)).clamp_min(1e-6)
            mt, st = tgt.mean((0, 1)), tgt.std((0, 1)).clamp_min(1e-6)
            setattr(fs_c, mod, (tgt - mt) / st * ss + ms)
        print("adaptation : vecteurs CREMA-D alignés sur les statistiques RAVDESS")
    preds, infos = [], []
    for seed in cfg["seeds"]:
        split = train_val_split(fs_r.meta, max(2, 2 * cfg["eval"]["n_val_actors"]), seed)
        p, info = run_split(cfg, fs_r, split, seed, [("cremad", fs_c, np.arange(len(fs_c.meta)))],
                            out / "checkpoints" / f"cross_s{seed}")
        preds.append(p)
        infos.append(info)
        print(json.dumps({k: info[k] for k in ("seed", "late_w_audio")}))
    pd.concat(preds).to_csv(out / "predictions_cross.csv.gz", index=False)
    pd.DataFrame(infos).to_csv(out / "runs_cross.csv", index=False)
