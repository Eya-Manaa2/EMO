"""Temperature scaling (Guo et al., 2017) : un seul scalaire T > 0 appris sur la validation.

Il ne change pas la classe prédite (argmax), seulement la confiance.
"""
from __future__ import annotations

import numpy as np
import torch


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(log_t.detach().exp())
    return float(np.clip(T, 0.05, 20.0))


def probs_to_logits(p: np.ndarray) -> np.ndarray:
    """Pour la fusion tardive : log-probabilités utilisées comme logits."""
    return np.log(np.clip(p, 1e-12, None))
