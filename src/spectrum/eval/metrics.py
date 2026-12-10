import numpy as np


def _check(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    if y.ndim != 1 or y.shape != s.shape:
        raise ValueError(f"labels and scores must be 1-D of equal length, got {y.shape} {s.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0/1")
    if y.min() == y.max():
        raise ValueError("labels need both classes")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    return y.astype(np.int64), s


def _roc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Weighted positive/negative mass per distinct score, highest score first: (B, K) each.
    order = np.argsort(-s, kind="stable")
    ss, ys = s[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ss)) + 1]
    ws = w[:, order]
    pos = np.add.reduceat(ws * ys, starts, axis=1)
    neg = np.add.reduceat(ws * (1 - ys), starts, axis=1)
    return pos, neg


def batch_metrics(
    y: np.ndarray, s: np.ndarray, weights: np.ndarray, threshold: float
) -> dict[str, np.ndarray]:
    """AUC, EER and accuracy at `threshold` for each row of `weights` (B, n); nan if a row
    leaves one class without weight."""
    y, s = _check(y, s)
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    if w.shape[1] != len(y):
        raise ValueError(f"weights must have length {len(y)}, got {w.shape}")
    pos, neg = _roc(y, s, w)
    tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
    n_pos, n_neg = tp[:, -1:], fp[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        # P(pos score > neg score) + half the ties, blocks in descending score order.
        auc_ = (pos * (n_neg - fp + 0.5 * neg)).sum(axis=1) / (n_pos * n_neg)[:, 0]
        fpr = np.hstack([np.zeros_like(n_neg), fp / n_neg])
        fnr = 1 - np.hstack([np.zeros_like(n_pos), tp / n_pos])
        d = fpr - fnr
        k = np.argmax(d >= 0, axis=1)
        k = np.maximum(k, 1)
        rows = np.arange(len(w))
        d0, d1 = d[rows, k - 1], d[rows, k]
        t = -d0 / (d1 - d0)
        eer_ = fpr[rows, k - 1] + t * (fpr[rows, k] - fpr[rows, k - 1])
    bad = (n_pos[:, 0] == 0) | (n_neg[:, 0] == 0)
    auc_[bad], eer_[bad] = np.nan, np.nan
    correct = ((s >= threshold).astype(np.int64) == y).astype(np.float64)
    acc = (w @ correct) / w.sum(axis=1)
    return {"auc": auc_, "eer": eer_, "acc": acc}


def _one(
    y: np.ndarray, s: np.ndarray, w: np.ndarray | None, threshold: float = 0.0
) -> dict[str, np.ndarray]:
    weights = np.ones(len(s)) if w is None else np.asarray(w, dtype=np.float64)
    return batch_metrics(y, s, weights[None], threshold)


def auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(_one(y, s, w)["auc"][0])


def eer(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(_one(y, s, w)["eer"][0])


def accuracy(y: np.ndarray, s: np.ndarray, threshold: float, w: np.ndarray | None = None) -> float:
    return float(_one(y, s, w, threshold)["acc"][0])


def class_rates(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    """True-positive rate on fakes (label 1) and true-negative rate on reals at `threshold`."""
    pred = s >= threshold
    return {"tpr": float(pred[y == 1].mean()), "tnr": float((~pred[y == 0]).mean())}


def youden_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Score threshold (predict positive when s >= t) maximising TPR - FPR; highest on ties."""
    y, s = _check(y, s)
    pos, neg = _roc(y, s, np.ones((1, len(s))))
    j = np.cumsum(pos[0]) / pos.sum() - np.cumsum(neg[0]) / neg.sum()
    distinct = np.sort(np.unique(s))[::-1]
    return float(distinct[int(np.argmax(j))])
