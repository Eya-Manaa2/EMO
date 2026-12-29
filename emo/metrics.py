"""Métriques de performance, de calibration et intervalles de confiance."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def softmax(z, T: float = 1.0):
    z = np.asarray(z, np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs, y, n_bins: int = 15) -> float:
    """Expected Calibration Error (confiance top-1, bacs de largeur égale)."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def reliability(probs, y, n_bins: int = 15):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()),
                         conf=float(conf[m].mean()) if m.any() else np.nan,
                         acc=float(correct[m].mean()) if m.any() else np.nan))
    return rows


def brier(probs, y) -> float:
    """Score de Brier multiclasse : moyenne de sum_k (p_k - 1[y=k])^2 (0 = parfait, 2 = pire)."""
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(probs, y) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())


def all_metrics(probs, y, n_bins: int = 15) -> dict:
    pred = probs.argmax(1)
    return dict(
        acc=float((pred == y).mean()),
        uar=float(balanced_accuracy_score(y, pred)),          # rappel moyen non pondéré
        macro_f1=float(f1_score(y, pred, average="macro", labels=np.arange(probs.shape[1]),
                                zero_division=0)),
        nll=nll(probs, y), brier=brier(probs, y), ece=ece(probs, y, n_bins),
        mean_conf=float(probs.max(1).mean()),
    )


def confusion(probs, y, n_classes):
    return confusion_matrix(y, probs.argmax(1), labels=np.arange(n_classes), normalize="true")


# ----------------------------------------------------------------------------- IC
def t_ci(values, level: float = 0.95, lo_bound: float = 0.0, hi_bound: float | None = None):
    """Moyenne et IC de Student sur des répétitions (graines), borné au domaine de la métrique."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float(v.mean()) if len(v) else np.nan, np.nan, np.nan
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = se * stats.t.ppf((1 + level) / 2, len(v) - 1)
    lo, hi = m - h, m + h
    lo = max(lo, lo_bound) if lo_bound is not None else lo
    hi = min(hi, hi_bound) if hi_bound is not None else hi
    return float(m), float(lo), float(hi)


def cluster_bootstrap(fn, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """IC par bootstrap en ré-échantillonnant les ACTEURS (pas les clips), car les clips
    d'un même acteur sont corrélés. `fn(idx)` calcule la statistique sur les indices idx."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    point = fn(np.arange(len(groups)))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        boots.append(fn(np.concatenate([members[g] for g in pick])))
    lo, hi = np.nanpercentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(point), float(lo), float(hi)
