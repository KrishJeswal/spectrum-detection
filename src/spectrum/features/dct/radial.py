from functools import cache

import numpy as np
from scipy.fft import dctn


@cache
def _bins(h: int, w: int, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    radii = np.hypot(*np.meshgrid(np.arange(h), np.arange(w), indexing="ij")).ravel()
    edges = np.linspace(0.0, float(np.hypot(h - 1, w - 1)) + 1e-9, bins + 1)
    idx = np.clip(np.digitize(radii, edges) - 1, 0, bins - 1)
    counts = np.bincount(idx, minlength=bins)
    order = np.argsort(idx, kind="stable")
    nonempty = np.flatnonzero(counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[nonempty]
    return order, nonempty, starts, counts[nonempty]


def radial_spectrum_batch(ys: np.ndarray, bins: int, eps: float) -> np.ndarray:
    n, h, w = ys.shape
    order, nonempty, starts, counts = _bins(h, w, bins)
    logs = np.log(np.abs(np.asarray(dctn(ys, type=2, norm="ortho", axes=(1, 2)))) + eps)
    means = np.add.reduceat(logs.reshape(n, -1)[:, order], starts, axis=1) / counts
    if len(nonempty) == bins:
        return means
    # Small images have fewer distinct radii than bins: fill empty bins from neighbours.
    grid = np.arange(bins)
    return np.stack([np.interp(grid, nonempty, row) for row in means])


def radial_spectrum(y: np.ndarray, bins: int, eps: float) -> np.ndarray:
    return radial_spectrum_batch(y[None], bins, eps)[0]
