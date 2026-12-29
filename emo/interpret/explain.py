"""Interprétabilité.

* Vidéo : Grad-CAM sur la dernière couche convolutive de l'encodeur visuel. Le gradient part
  du logit de la classe prédite, traverse le modèle temporel, le ré-échantillonnage et l'encodeur
  (poids gelés mais différentiables) jusqu'aux cartes d'activation de chaque image.
  Les visages étant recadrés de la même façon, on moyenne les cartes par émotion.
* Audio : importance par occlusion. On masque une tranche de temps (ou une bande de fréquences
  Mel) du spectrogramme et on mesure la chute de probabilité de la classe prédite.
  (Avec wav2vec2, qui lit la forme d'onde, seule l'occlusion temporelle est possible.)

Chaque clip est expliqué par le modèle qui ne l'a PAS vu à l'entraînement : modèle du fold où
l'acteur était en test (RAVDESS), modèle cross-corpus (CREMA-D).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ..config import run_dir  # noqa: E402
from ..encoders.encoders import build_audio_encoder, build_video_encoder  # noqa: E402
from ..encoders.extract import load_audio_input  # noqa: E402
from ..models.temporal import UniModel, resample_seq  # noqa: E402
from ..preprocess.run import clip_paths  # noqa: E402
from ..preprocess.video import load_faces  # noqa: E402
from ..train import get_device  # noqa: E402

INK2 = "#666666"


def _load_uni(path, modality, d_in, C, mcfg, device):
    m = UniModel(modality, d_in, C, mcfg)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


def _ckpt_for(out, row, runs_cv: pd.DataFrame | None, seed: int, kind: str):
    if row.dataset == "cremad":
        return out / "checkpoints" / f"cross_s{seed}_{kind}.pt"
    r = runs_cv[(runs_cv.seed == seed) & runs_cv.test_actors.str.split(",").apply(lambda a: row.actor in a)]
    return out / "checkpoints" / f"cv_s{seed}_f{int(r.fold.iloc[0])}_{kind}.pt"


def gradcam_clip(enc, model, imgs, n_steps, device, target=None):
    acts = {}

    def hook(_m, _i, o):
        # coupe le graphe ici et en fait une feuille : son .grad = dlogit/dactivations
        o = o.detach().requires_grad_(True)
        acts["a"] = o
        return o

    h1 = enc.target_layer.register_forward_hook(hook)
    try:
        x = torch.from_numpy(imgs).to(device)
        feats = enc(x)                                      # (T, D)
        seq = resample_seq(feats, n_steps)[None]            # (1, n_steps, D)
        logits = model(dict(video=seq))
        k = int(logits.argmax()) if target is None else target
        model.zero_grad()
        logits[0, k].backward()
        A, G = acts["a"].detach(), acts["a"].grad              # (T, c, h, w)
        w = G.mean((2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=imgs.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), k, torch.softmax(logits, -1)[0].detach().cpu().numpy()
    finally:
        h1.remove()


@torch.no_grad()
def occlusion_clip(enc, model, x, n, n_steps, device, n_time, n_freq):
    """x : mel (T, F) ou wav (S,) ; renvoie importance temps (n_time,), fréquence (n_freq,) ou None."""
    def prob(xb):
        seq, L = enc(xb.to(device), torch.full((xb.shape[0],), n, device=device))
        seqs = torch.stack([resample_seq(s, n_steps, int(l)) for s, l in zip(seq, L)])
        return torch.softmax(model(dict(audio=seqs)), -1).cpu()

    base = prob(x[None])[0]
    k = int(base.argmax())
    fill = getattr(enc, "pad_value", 0.0) if enc.input_kind == "mel" else 0.0
    t_edges = np.linspace(0, x.shape[0], n_time + 1).astype(int)
    variants = []
    for a, b in zip(t_edges[:-1], t_edges[1:]):
        v = x.clone()
        v[a:b] = fill
        variants.append(v)
    f_imp = None
    if enc.input_kind == "mel":
        f_edges = np.linspace(0, x.shape[1], n_freq + 1).astype(int)
        for a, b in zip(f_edges[:-1], f_edges[1:]):
            v = x.clone()
            v[:, a:b] = fill
            variants.append(v)
    drops = []
    for i in range(0, len(variants), 8):
        drops.append(base[k] - prob(torch.stack(variants[i: i + 8]))[:, k])
    drops = torch.cat(drops).numpy()
    t_imp = drops[:n_time]
    if enc.input_kind == "mel":
        f_imp = drops[n_time:]
    return t_imp, f_imp, k


def run_interpret(cfg):
    out = run_dir(cfg)
    rep = out / "report"
    rep.mkdir(exist_ok=True)
    device = get_device(cfg["device"])
    classes, C = cfg["data"]["classes"], len(cfg["data"]["classes"])
    icfg, mcfg, n_steps = cfg["interpret"], cfg["model"], cfg["model"]["n_steps"]
    seed = cfg["seeds"][0]
    runs_cv = pd.read_csv(out / "runs_cv.csv") if (out / "runs_cv.csv").exists() else None

    metas = []
    wanted = icfg.get("datasets") or ["ravdess", "cremad"]
    if runs_cv is not None and "ravdess" in wanted:
        metas.append(pd.read_csv(out / "index_ravdess.csv"))
    if (out / "checkpoints" / f"cross_s{seed}_audio.pt").exists() and "cremad" in wanted:
        metas.append(pd.read_csv(out / "index_cremad.csv"))
    rows_all = []

    venc = build_video_encoder(cfg["encoders"]).to(device).eval()
    for p in venc.parameters():
        p.requires_grad_(False)
    aenc = build_audio_encoder(cfg["encoders"]).to(device).eval()

    torch.set_grad_enabled(True)
    for meta in metas:
        ds = meta.dataset.iloc[0]
        # échantillon équilibré par émotion
        sample = (meta.sample(frac=1.0, random_state=seed)
                      .groupby("emotion").head(max(1, icfg["n_clips"] // C)))
        cams, faces, t_imps, f_imps, examples = {e: [] for e in classes}, {e: [] for e in classes}, \
            {e: [] for e in classes}, {e: [] for e in classes}, []
        for row in sample.itertuples():
            fpath = clip_paths(cfg["cache_dir"], row.dataset, row.clip_id)["faces"]
            if not fpath.exists():
                continue
            imgs = load_faces(fpath)
            vm = _load_uni(_ckpt_for(out, row, runs_cv, seed, "video"), "video", venc.dim, C, mcfg, device)
            cam, kv, _ = gradcam_clip(venc, vm, imgs, n_steps, device)
            cams[row.emotion].append(cam.mean(0))
            faces[row.emotion].append(imgs.mean(0))
            if len(examples) < 6:
                mid = len(imgs) // 2
                examples.append((imgs[mid], cam[mid], row.emotion, classes[kv]))

            x = load_audio_input(cfg["cache_dir"], row.dataset, row.clip_id, aenc.input_kind)
            am = _load_uni(_ckpt_for(out, row, runs_cv, seed, "audio"), "audio", aenc.dim, C, mcfg, device)
            t_imp, f_imp, ka = occlusion_clip(aenc, am, x, x.shape[0], n_steps, device,
                                              icfg["time_segments"], icfg["freq_bands"])
            t_imps[row.emotion].append(t_imp)
            if f_imp is not None:
                f_imps[row.emotion].append(f_imp)
            rows_all.append(dict(dataset=ds, clip_id=row.clip_id, emotion=row.emotion,
                                 pred_video=classes[kv], pred_audio=classes[ka],
                                 **{f"t{i}": v for i, v in enumerate(t_imp)},
                                 **({f"f{i}": v for i, v in enumerate(f_imp)} if f_imp is not None else {})))
        _fig_gradcam(cams, faces, examples, classes, rep / f"interpret_video_gradcam_{ds}.png", ds)
        _fig_audio(t_imps, f_imps, classes, cfg, rep / f"interpret_audio_occlusion_{ds}.png", ds)
    pd.DataFrame(rows_all).to_csv(rep / f"interpret_per_clip_{'_'.join(wanted)}.csv", index=False)
    print(f"interprétabilité écrite dans {rep}")


def _fig_gradcam(cams, faces, examples, classes, path, ds):
    fig, axes = plt.subplots(2, len(classes), figsize=(2.2 * len(classes), 5.6))
    for j, e in enumerate(classes):
        ax = axes[0, j]
        if cams[e]:
            face = np.mean(faces[e], 0).astype(np.uint8)
            ax.imshow(face)
            ax.imshow(np.mean(cams[e], 0), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ax.set_title(f"{e} (n={len(cams[e])})", fontsize=9)
        ax.axis("off")
    for j in range(len(classes)):
        ax = axes[1, j]
        ax.axis("off")
        if j < len(examples):
            img, cam, true, pred = examples[j]
            ax.imshow(img)
            ax.imshow(cam, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            ax.set_title(f"vrai {true} / prédit {pred}", fontsize=8)
    fig.suptitle(f"Grad-CAM vidéo ({ds}) — haut : moyenne par émotion ; bas : exemples")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig_audio(t_imps, f_imps, classes, cfg, path, ds):
    from ..preprocess.audio import _hz_to_mel
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    has_f = any(len(v) for v in f_imps.values())
    fig, axes = plt.subplots(1, 2 if has_f else 1, figsize=(11 if has_f else 6, 3.6))
    axes = np.atleast_1d(axes)
    T = np.array([np.mean(t_imps[e], 0) if t_imps[e] else np.full(cfg["interpret"]["time_segments"], np.nan)
                  for e in classes])
    vmax = np.nanmax(np.abs(T)) or 1
    axes[0].imshow(np.clip(T, 0, None), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    axes[0].set_yticks(range(len(classes)), classes)
    axes[0].set_xticks([0, T.shape[1] - 1], ["début", "fin"])
    axes[0].set_xlabel("tranche de temps (durée normalisée)")
    axes[0].set_title("Chute de proba. quand on masque une tranche de temps", fontsize=9)
    if has_f:
        Fm = np.array([np.mean(f_imps[e], 0) if f_imps[e] else np.full(cfg["interpret"]["freq_bands"], np.nan)
                       for e in classes])
        nb = Fm.shape[1]
        sr, n_mels = cfg["preprocess"]["sample_rate"], cfg["preprocess"]["n_mels"]
        mel_max = _hz_to_mel(sr / 2)
        edges_hz = 700 * (np.exp(np.linspace(_hz_to_mel(20), mel_max, nb + 1) / 1127) - 1)
        axes[1].imshow(np.clip(Fm, 0, None), aspect="auto", cmap=cmap, vmin=0,
                       vmax=np.nanmax(np.abs(Fm)) or 1)
        axes[1].set_yticks(range(len(classes)), classes)
        ticks = np.linspace(0, nb - 1, 5).astype(int)
        axes[1].set_xticks(ticks, [f"{edges_hz[t] / 1000:.1f}k" for t in ticks])
        axes[1].set_xlabel("bande Mel (borne basse, Hz)")
        axes[1].set_title("… quand on masque une bande de fréquences", fontsize=9)
    fig.suptitle(f"Importance audio par occlusion ({ds})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
