import numpy as np
import torch

from cxr.losses import FocalLoss, WeightedBCE, compute_pos_weight
from cxr.metrics import compute_metrics, macro_auc, optimize_thresholds


def _toy(n=400, c=3, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < [0.5, 0.2, 0.05]).astype(np.float32)
    p = np.clip(y * 0.6 + rng.random((n, c)) * 0.5, 0, 1)
    return y, p


def test_perfect_predictions():
    y = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=float)
    m = compute_metrics(y, y.copy(), ["a", "b"])
    assert m.loc["macro", "roc_auc"] == 1.0
    assert m.loc["macro", "f1"] == 1.0
    assert m.loc["a", "sensitivity"] == 1.0 and m.loc["a", "specificity"] == 1.0


def test_metrics_table_shape():
    y, p = _toy()
    m = compute_metrics(y, p, ["a", "b", "c"])
    assert list(m.index) == ["a", "b", "c", "macro"]
    for col in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1"):
        assert col in m.columns


def test_optimized_thresholds_improve_f1():
    y, p = _toy()
    t = optimize_thresholds(y, p, "f1")
    default = compute_metrics(y, p, list("abc"))
    tuned = compute_metrics(y, p, list("abc"), t)
    assert tuned.loc["macro", "f1"] >= default.loc["macro", "f1"] - 1e-9
    assert np.all((t > 0) & (t <= 1))
    assert optimize_thresholds(y, p, "youden").shape == (3,)


def test_single_class_column_is_nan_safe():
    y = np.zeros((10, 2)); y[:5, 0] = 1
    p = np.random.default_rng(0).random((10, 2))
    m = compute_metrics(y, p, ["a", "b"])
    assert np.isnan(m.loc["b", "roc_auc"])
    assert not np.isnan(macro_auc(y, p))


def test_pos_weight_and_losses():
    labels = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=np.float32)
    w = compute_pos_weight(labels)
    assert torch.allclose(w, torch.tensor([3.0, 3.0]))
    logits = torch.zeros(4, 2)
    y = torch.from_numpy(labels)
    assert WeightedBCE(w)(logits, y) > WeightedBCE(None)(logits, y)
    assert FocalLoss()(logits, y) < WeightedBCE(None)(logits, y)
