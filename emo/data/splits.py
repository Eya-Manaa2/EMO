"""Découpages PAR ACTEUR : un acteur de test n'est jamais vu à l'entraînement.

`actor_folds` renvoie, pour une graine donnée, K folds (train / val / test) disjoints
au niveau acteur et équilibrés en genre. `assert_no_leakage` est appelé à chaque run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _balanced_actor_order(meta: pd.DataFrame, rng: np.random.Generator) -> list[list[str]]:
    by_g = {g: list(rng.permutation(sorted(meta.loc[meta.gender == g, "actor"].unique())))
            for g in sorted(meta.gender.unique())}
    return list(by_g.values())


def actor_folds(meta: pd.DataFrame, n_folds: int, n_val_actors: int, seed: int):
    """Liste de dicts {train, val, test} (listes d'acteurs)."""
    rng = np.random.default_rng(seed)
    groups = _balanced_actor_order(meta, rng)
    folds_test: list[list[str]] = [[] for _ in range(n_folds)]
    for actors in groups:  # répartition round-robin par genre -> folds équilibrés
        for i, a in enumerate(actors):
            folds_test[i % n_folds].append(a)
    all_actors = sorted(meta.actor.unique())
    out = []
    for k in range(n_folds):
        test = sorted(folds_test[k])
        rest = [a for a in all_actors if a not in test]
        val = _pick_val(meta, rest, n_val_actors, rng)
        train = sorted(a for a in rest if a not in val)
        out.append(dict(fold=k, train=train, val=val, test=test))
    return out


def train_val_split(meta: pd.DataFrame, n_val_actors: int, seed: int):
    """Tous les acteurs pour l'entraînement sauf `n_val_actors` (cross-corpus)."""
    rng = np.random.default_rng(seed)
    actors = sorted(meta.actor.unique())
    val = _pick_val(meta, actors, n_val_actors, rng)
    return dict(fold=-1, train=sorted(a for a in actors if a not in val), val=val, test=[])


def _pick_val(meta, candidates, n, rng):
    g = meta.drop_duplicates("actor").set_index("actor").gender
    cands = list(rng.permutation(candidates))
    val, genders = [], sorted(g.loc[candidates].unique())
    # alterne les genres pour une validation équilibrée
    while len(val) < n and cands:
        want = genders[len(val) % len(genders)]
        pick = next((a for a in cands if g[a] == want), cands[0])
        val.append(pick)
        cands.remove(pick)
    return sorted(val)


def assert_no_leakage(split: dict) -> None:
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (tr & va), f"fuite train/val : {tr & va}"
    assert not (tr & te), f"fuite train/test : {tr & te}"
    assert not (va & te), f"fuite val/test : {va & te}"
