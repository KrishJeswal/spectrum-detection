import numpy as np
from scipy.fft import dctn

BT601 = np.array([0.299, 0.587, 0.114])


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float64) @ BT601


def _half(y: np.ndarray) -> np.ndarray:
    *lead, h, w = y.shape
    return y.reshape(*lead, h // 2, 2, w // 2, 2).mean(axis=(-3, -1))


def pyramid(y: np.ndarray, levels: int) -> list[np.ndarray]:
    h, w = y.shape[-2:]
    if h % 2 ** (levels - 1) or w % 2 ** (levels - 1):
        raise ValueError(
            f"size {h}x{w} must be divisible by {2 ** (levels - 1)} for {levels} levels"
        )
    out = [y]
    for _ in range(levels - 1):
        out.append(_half(out[-1]))
    return out


def block_stats_batch(ys: np.ndarray, block: int, eps: float) -> np.ndarray:
    n, h, w = ys.shape
    if h % block or w % block:
        raise ValueError(f"size {h}x{w} must be divisible by block size {block}")
    blocks = ys.reshape(n, h // block, block, w // block, block).transpose(0, 1, 3, 2, 4)
    coeffs = np.asarray(
        dctn(blocks.reshape(n, -1, block, block), type=2, norm="ortho", axes=(-2, -1))
    )
    # Row-major (u, v) order with DC (0, 0) dropped: the handoff's AC index order.
    logs = np.log(np.abs(coeffs.reshape(n, -1, block * block)[:, :, 1:]) + eps)
    return np.concatenate([logs.mean(axis=1), logs.std(axis=1)], axis=1)


def block_stats(y: np.ndarray, block: int, eps: float) -> np.ndarray:
    return block_stats_batch(y[None], block, eps)[0]
