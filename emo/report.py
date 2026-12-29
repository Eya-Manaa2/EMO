"""Tables et figures à partir des fichiers predictions_*.csv.gz (aucun ré-entraînement).

Sorties dans runs/<exp>/report/ :
  table_main.csv / .md       ablations × calibration, moyenne et IC 95 % sur les graines
  table_differences.csv      écarts appariés entre modèles (bootstrap par acteur)
  table_gender.csv           performances et calibration par genre + écart F−M
  table_actor.csv            UAR par acteur
  fig_reliability_*.png      diagrammes de fiabilité, brut vs temperature scaling
  fig_confusion_*.png        matrices de confusion
  fig_actor_*.png            UAR par acteur
  report.md                  synthèse
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from .config import run_dir  # noqa: E402
from .metrics import all_metrics, cluster_bootstrap, confusion, ece, reliability, t_ci  # noqa: E402

MODEL_ORDER = ["audio", "video", "fusion_early", "fusion_late"]
MODEL_LABEL = {"audio": "Audio seul", "video": "Vidéo seule",
               "fusion_early": "Fusion précoce", "fusion_late": "Fusion tardive"}
COLORS = {"audio": "#257de0", "video": "#f47230", "fusion_early": "#00b894", "fusion_late": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def _probs(df, C, cal: bool):
    return df[[f"{'q' if cal else 'p'}{k}" for k in range(C)]].to_numpy(np.float64)


def _n_classes(df):
    return sum(1 for c in df.columns if c.startswith("p") and c[1:].isdigit())


def main_table(df, C, n_bins):
    rows = []
    for (model, seed), g in df.groupby(["model", "seed"]):
        y = g.label.to_numpy()
        for cal in (False, True):
            m = all_metrics(_probs(g, C, cal), y, n_bins)
            rows.append(dict(model=model, seed=seed, calibration="TS" if cal else "brut", **m))
    per_seed = pd.DataFrame(rows)
    agg = []
    for (model, calib), g in per_seed.groupby(["model", "calibration"]):
        r = dict(model=model, calibration=calib, n_seeds=len(g))
        for k in ["acc", "uar", "macro_f1", "nll", "brier", "ece", "mean_conf"]:
            m, lo, hi = t_ci(g[k], hi_bound=None if k in ("nll", "brier") else 1.0)
            r.update({k: m, f"{k}_lo": lo, f"{k}_hi": hi})
        agg.append(r)
    agg = pd.DataFrame(agg)
    agg["order"] = agg.model.map(MODEL_ORDER.index)
    return per_seed, agg.sort_values(["order", "calibration"]).drop(columns="order")


def differences(df, C, n_boot):
    """UAR(A) − UAR(B), mêmes clips et mêmes graines, IC par bootstrap sur les acteurs."""
    wide = {m: g.sort_values(["seed", "clip_id"]).reset_index(drop=True) for m, g in df.groupby("model")}
    ref = wide["audio"]
    y, actors = ref.label.to_numpy(), ref.actor.to_numpy()
    pred = {m: _probs(w, C, False).argmax(1) for m, w in wide.items()}
    pairs = [("fusion_early", "audio"), ("fusion_early", "video"), ("fusion_late", "audio"),
             ("fusion_late", "video"), ("fusion_early", "fusion_late"), ("audio", "video")]
    rows = []
    for a, b in pairs:
        if a not in pred or b not in pred:
            continue
        fn = lambda i, a=a, b=b: (balanced_accuracy_score(y[i], pred[a][i])
                                  - balanced_accuracy_score(y[i], pred[b][i]))
        d, lo, hi = cluster_bootstrap(fn, actors, n_boot)
        rows.append(dict(comparison=f"{a} − {b}", delta_uar=d, lo=lo, hi=hi,
                         significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def gender_table(df, C, n_bins, n_boot):
    rows = []
    for model, g in df.groupby("model"):
        for cal in (False, True):
            P, y = _probs(g, C, cal), g.label.to_numpy()
            r = dict(model=model, calibration="TS" if cal else "brut")
            for sex in ("F", "M"):
                per_seed = []
                for _, gs in g[g.gender == sex].groupby("seed"):
                    per_seed.append(all_metrics(_probs(gs, C, cal), gs.label.to_numpy(), n_bins))
                for k in ("uar", "ece"):
                    m, lo, hi = t_ci([d[k] for d in per_seed], hi_bound=1.0)
                    r.update({f"{k}_{sex}": m, f"{k}_{sex}_lo": lo, f"{k}_{sex}_hi": hi})
            sexv, actors = g.gender.to_numpy(), g.actor.to_numpy()

            def gap(i, P=P, y=y, sexv=sexv):
                f, m_ = i[sexv[i] == "F"], i[sexv[i] == "M"]
                if len(f) == 0 or len(m_) == 0:
                    return np.nan
                return (balanced_accuracy_score(y[f], P[f].argmax(1))
                        - balanced_accuracy_score(y[m_], P[m_].argmax(1)))
            d, lo, hi = cluster_bootstrap(gap, actors, n_boot)
            r.update(gap_uar_F_minus_M=d, gap_lo=lo, gap_hi=hi)
            rows.append(r)
    return pd.DataFrame(rows)


def actor_table(df, C):
    rows = []
    for (model, actor), g in df.groupby(["model", "actor"]):
        P, y = _probs(g, C, False), g.label.to_numpy()
        rows.append(dict(model=model, actor=actor, gender=g.gender.iloc[0], n=len(g),
                         uar=balanced_accuracy_score(y, P.argmax(1)),
                         ece_ts=ece(_probs(g, C, True), y)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def fig_reliability(df, C, n_bins, path, title):
    models = [m for m in MODEL_ORDER if m in df.model.unique()]
    fig, axes = plt.subplots(2, len(models), figsize=(3.2 * len(models), 6.4), sharex=True, sharey=True)
    for j, m in enumerate(models):
        g = df[df.model == m]
        for i, cal in enumerate((False, True)):
            ax = axes[i, j]
            P, y = _probs(g, C, cal), g.label.to_numpy()
            rel = pd.DataFrame(reliability(P, y, n_bins)).dropna()
            ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
            ax.bar((rel.lo + rel.hi) / 2, rel.acc, width=(1 / n_bins) - 0.01, color=COLORS[m],
                   alpha=0.85, edgecolor="white", linewidth=1)
            ax.set_title(f"{MODEL_LABEL[m]} · {'TS' if cal else 'brut'}\n"
                         f"ECE {ece(P, y, n_bins):.3f}", fontsize=9)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("confiance")
            if j == 0:
                ax.set_ylabel("exactitude")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_confusion(df, C, classes, path, title):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    models = [m for m in MODEL_ORDER if m in df.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.8))
    for ax, m in zip(np.atleast_1d(axes), models):
        g = df[df.model == m]
        cm = confusion(_probs(g, C, False), g.label.to_numpy(), C)
        ax.imshow(cm, vmin=0, vmax=1, cmap=cmap)
        for i in range(C):
            for k in range(C):
                ax.text(k, i, f"{cm[i, k]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, k] > 0.55 else INK)
        ax.set_xticks(range(C), [c[:4] for c in classes], rotation=45)
        ax.set_yticks(range(C), [c[:4] for c in classes])
        ax.set_title(MODEL_LABEL[m], fontsize=9)
        ax.set_xlabel("prédit")
    np.atleast_1d(axes)[0].set_ylabel("vrai")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_actor(at, path, title):
    models = [m for m in MODEL_ORDER if m in at.model.unique()]
    actors = (at[at.model == models[0]].sort_values(["gender", "actor"]).actor.tolist())
    many = len(actors) > 30
    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(actors)) if not many else 10, 4))
    if many:  # CREMA-D : distribution par genre plutôt que 91 barres
        for j, m in enumerate(models):
            for s, sex in enumerate(("F", "M")):
                v = at[(at.model == m) & (at.gender == sex)].uar
                x = j * 3 + s
                ax.boxplot(v, positions=[x], widths=0.7, patch_artist=True,
                           boxprops=dict(facecolor=COLORS[m], alpha=0.85 if sex == "F" else 0.45),
                           medianprops=dict(color=INK))
        ax.set_xticks([j * 3 + 0.5 for j in range(len(models))], [MODEL_LABEL[m] for m in models])
        ax.text(0.01, 0.98, "boîte foncée = femmes, claire = hommes", transform=ax.transAxes,
                va="top", color=INK2, fontsize=8)
    else:
        w = 0.8 / len(models)
        x = np.arange(len(actors))
        for j, m in enumerate(models):
            v = at[at.model == m].set_index("actor").loc[actors].uar
            ax.bar(x + (j - (len(models) - 1) / 2) * w, v, width=w - 0.02, color=COLORS[m],
                   label=MODEL_LABEL[m], edgecolor="white", linewidth=0.5)
        g = at[at.model == models[0]].set_index("actor").loc[actors].gender
        ax.set_xticks(x, [f"{a}\n{s}" for a, s in zip(actors, g)], fontsize=7)
        ax.legend(frameon=False, ncol=len(models), loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_ylabel("UAR")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(m, lo, hi, pct=True):
    if pct:
        return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def _md_main(agg):
    lines = ["| Modèle | Calib. | UAR % | Acc % | F1 macro % | NLL | Brier | ECE |",
             "|---|---|---|---|---|---|---|---|"]
    for r in agg.itertuples():
        g = r._asdict()
        lines.append("| " + " | ".join([
            MODEL_LABEL[r.model], r.calibration,
            _fmt(g["uar"], g["uar_lo"], g["uar_hi"]), _fmt(g["acc"], g["acc_lo"], g["acc_hi"]),
            _fmt(g["macro_f1"], g["macro_f1_lo"], g["macro_f1_hi"]),
            _fmt(g["nll"], g["nll_lo"], g["nll_hi"], False),
            _fmt(g["brier"], g["brier_lo"], g["brier_hi"], False),
            _fmt(g["ece"], g["ece_lo"], g["ece_hi"], False)]) + " |")
    return "\n".join(lines)


def make_report(cfg):
    out = run_dir(cfg)
    rep = out / "report"
    rep.mkdir(exist_ok=True)
    classes = cfg["data"]["classes"]
    n_bins, n_boot = cfg["eval"]["ece_bins"], cfg["eval"]["bootstrap"]
    md = [f"# Rapport — {cfg['exp_name']}", "",
          "IC 95 % : Student sur les graines (tables principales) ; bootstrap par acteur "
          "(différences et écarts de genre). UAR = rappel moyen non pondéré.", ""]
    for name, f, label in [("cv", "predictions_cv.csv.gz", "RAVDESS, CV par acteur"),
                           ("cross", "predictions_cross.csv.gz", "RAVDESS → CREMA-D")]:
        if not (out / f).exists():
            continue
        df = pd.read_csv(out / f)
        C = _n_classes(df)
        per_seed, agg = main_table(df, C, n_bins)
        per_seed.to_csv(rep / f"table_main_per_seed_{name}.csv", index=False)
        agg.to_csv(rep / f"table_main_{name}.csv", index=False)
        diff = differences(df, C, n_boot)
        diff.to_csv(rep / f"table_differences_{name}.csv", index=False)
        gt = gender_table(df, C, n_bins, n_boot)
        gt.to_csv(rep / f"table_gender_{name}.csv", index=False)
        at = actor_table(df, C)
        at.to_csv(rep / f"table_actor_{name}.csv", index=False)
        fig_reliability(df, C, n_bins, rep / f"fig_reliability_{name}.png", f"Fiabilité — {label}")
        fig_confusion(df, C, classes, rep / f"fig_confusion_{name}.png", f"Confusions — {label}")
        fig_actor(at, rep / f"fig_actor_{name}.png", f"UAR par acteur — {label}")
        md += [f"## {label}", "", _md_main(agg), "", "### Écarts entre modèles (UAR, points)", "",
               "| Comparaison | Δ UAR | IC 95 % | significatif |", "|---|---|---|---|"]
        md += [f"| {r.comparison} | {100 * r.delta_uar:+.1f} | [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}] | "
               f"{'oui' if r.significant else 'non'} |" for r in diff.itertuples()]
        md += ["", "### Genre (UAR brute, écart F − M)", "",
               "| Modèle | UAR F % | UAR M % | Écart F−M (IC 95 %) | ECE F (TS) | ECE M (TS) |",
               "|---|---|---|---|---|---|"]
        for model in MODEL_ORDER:
            r0 = gt[(gt.model == model) & (gt.calibration == "brut")]
            r1 = gt[(gt.model == model) & (gt.calibration == "TS")]
            if r0.empty:
                continue
            r0, r1 = r0.iloc[0], r1.iloc[0]
            md.append(f"| {MODEL_LABEL[model]} | {100 * r0.uar_F:.1f} | {100 * r0.uar_M:.1f} | "
                      f"{100 * r0.gap_uar_F_minus_M:+.1f} [{100 * r0.gap_lo:+.1f}, {100 * r0.gap_hi:+.1f}] | "
                      f"{r1.ece_F:.3f} | {r1.ece_M:.3f} |")
        md += ["", f"![fiabilité](fig_reliability_{name}.png)", "",
               f"![confusions](fig_confusion_{name}.png)", "", f"![acteurs](fig_actor_{name}.png)", ""]
    interp = sorted(rep.glob("interpret_*.png"))
    if interp:
        md += ["## Interprétabilité", ""] + [f"![{f.stem}]({f.name})\n" for f in interp]
    (rep / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"rapport écrit dans {rep / 'report.md'}")
    return rep
