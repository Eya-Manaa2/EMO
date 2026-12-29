import numpy as np
import pandas as pd
import pytest

from emo.calibration import fit_temperature
from emo.data.splits import actor_folds, assert_no_leakage, train_val_split
from emo.metrics import brier, ece, softmax, t_ci
from emo.preprocess.audio import log_mel


def _meta(n_actors=24, clips=10):
    rows = [dict(actor=f"R{a:02d}", gender="M" if a % 2 else "F") for a in range(1, n_actors + 1)
            for _ in range(clips)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_actor_folds_are_disjoint_and_cover_everyone(seed):
    meta = _meta()
    folds = actor_folds(meta, n_folds=6, n_val_actors=2, seed=seed)
    tested = []
    for f in folds:
        assert_no_leakage(f)
        assert set(f["train"]) | set(f["val"]) | set(f["test"]) == set(meta.actor)
        g = meta.drop_duplicates("actor").set_index("actor").gender
        assert (g[f["test"]] == "F").sum() == (g[f["test"]] == "M").sum()   # équilibré en genre
        tested += f["test"]
    assert sorted(tested) == sorted(meta.actor.unique())                    # chaque acteur testé 1 fois


def test_leakage_is_detected():
    with pytest.raises(AssertionError):
        assert_no_leakage(dict(train=["R01", "R02"], val=["R03"], test=["R02"]))


def test_train_val_split():
    s = train_val_split(_meta(), 4, 0)
    assert len(s["val"]) == 4 and not set(s["val"]) & set(s["train"])


def test_metrics_perfect_and_uniform():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert brier(perfect, y) == 0 and ece(perfect, y) == 0
    uni = np.full((4, 3), 1 / 3)
    assert abs(brier(uni, y) - 2 / 3) < 1e-9


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, C = 4000, 5
    true_logits = rng.normal(0, 1.5, (n, C))
    y = np.array([rng.choice(C, p=p) for p in softmax(true_logits)])
    T = fit_temperature(true_logits * 3.0, y)           # modèle 3× trop confiant
    assert 2.5 < T < 3.5
    assert ece(softmax(true_logits * 3.0, T), y) < ece(softmax(true_logits * 3.0), y)


def test_t_ci_bounds():
    m, lo, hi = t_ci([0.98, 0.99, 1.0], hi_bound=1.0)
    assert lo <= m <= hi <= 1.0


def test_log_mel_shape():
    wav = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    mel = log_mel(wav)
    assert mel.shape == (98, 128) and np.isfinite(mel).all()
