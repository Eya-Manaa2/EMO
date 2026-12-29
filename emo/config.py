"""Chargement de la configuration YAML + surcharges `cle.sous_cle=valeur` en CLI."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml


class Cfg(dict):
    """dict accessible par attribut (cfg.train.lr)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _set(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    return d


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Cfg:
    with open(path) as f:
        raw = yaml.safe_load(f)
    base = raw.pop("base", None)
    if base:  # héritage simple : `base: default.yaml`
        parent = load_config(Path(path).parent / base)
        merged = copy.deepcopy(dict(parent))
        _deep_update(merged, raw)
        raw = merged
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set(raw, k, yaml.safe_load(v))
    return _wrap(raw)


def _deep_update(a: dict, b: dict) -> None:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_update(a[k], v)
        else:
            a[k] = v


def run_dir(cfg: Cfg) -> Path:
    p = Path(cfg.output_dir) / cfg.exp_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_config(cfg: Cfg, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg)), f, sort_keys=False, allow_unicode=True)
