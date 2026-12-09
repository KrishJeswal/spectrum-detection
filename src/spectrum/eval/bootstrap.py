import numpy as np

from spectrum.eval.metrics import auc, batch_metrics

_CHUNK = 250


def cluster_weights(groups: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) row weights: each resample draws as many groups as exist, with replacement,
    and every row carries its group's draw count (pHash clusters stay together)."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    pvals = np.full(n_groups, 1.0 / n_groups)
    out = np.empty((n_boot, len(inverse)), dtype=np.float32)
    for start in range(0, n_boot, _CHUNK):
        m = min(_CHUNK, n_boot - start)
        counts = np.stack([rng.multinomial(n_groups, pvals) for _ in range(m)])
        out[start : start + m] = counts[:, inverse]
    return out


def _check_level(level: float) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError(f"CI level must be in (0, 1), got {level}")
    tail = 100 * (1 - level) / 2
    return tail, 100 - tail


def bootstrap_ci(
    y: np.ndarray, s: np.ndarray, weights: np.ndarray, threshold: float, level: float
) -> dict[str, float]:
    lo_q, hi_q = _check_level(level)
    point = batch_metrics(y, s, np.ones((1, len(s))), threshold)
    parts = [
        batch_metrics(y, s, weights[i : i + _CHUNK], threshold)
        for i in range(0, len(weights), _CHUNK)
    ]
    out: dict[str, float] = {}
    for m in ("auc", "eer", "acc"):
        vals = np.concatenate([p[m] for p in parts])
        out[m] = float(point[m][0])
        out[f"{m}_lo"] = float(np.nanpercentile(vals, lo_q))
        out[f"{m}_hi"] = float(np.nanpercentile(vals, hi_q))
    return out


def paired_delta(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, weights: np.ndarray, level: float
) -> dict[str, float]:
    """AUC(a) - AUC(b) with both scored on the same resamples."""
    lo_q, hi_q = _check_level(level)
    deltas = np.concatenate(
        [
            batch_metrics(y, s_a, weights[i : i + _CHUNK], 0.0)["auc"]
            - batch_metrics(y, s_b, weights[i : i + _CHUNK], 0.0)["auc"]
            for i in range(0, len(weights), _CHUNK)
        ]
    )
    deltas = deltas[~np.isnan(deltas)]
    return {
        "delta": auc(y, s_a) - auc(y, s_b),
        "lo": float(np.percentile(deltas, lo_q)),
        "hi": float(np.percentile(deltas, hi_q)),
        "p_le_0": float(np.mean(deltas <= 0)),
    }
