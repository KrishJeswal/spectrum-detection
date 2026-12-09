from dataclasses import asdict, dataclass

import numpy as np

from spectrum.features.dct.block import block_stats_batch, luminance, pyramid
from spectrum.features.dct.radial import radial_spectrum_batch


@dataclass(frozen=True)
class DCTParams:
    block: int = 8
    eps: float = 1.0
    radial_bins: int = 64
    levels: int = 3

    @property
    def dim(self) -> int:
        return self.levels * 2 * (self.block * self.block - 1) + self.radial_bins

    def as_dict(self) -> dict[str, object]:
        return {**asdict(self), "dct": "scipy.fft.dctn type=2 norm=ortho", "luminance": "BT.601"}


DEFAULT_PARAMS = DCTParams()
DCT_DIM = DEFAULT_PARAMS.dim


def _check(images: np.ndarray, ndim: int) -> None:
    if (
        images.dtype != np.uint8
        or images.ndim != ndim
        or images.shape[-1] != 3
        or images.shape[-2] != images.shape[-3]
    ):
        raise ValueError(f"expected square RGB uint8 image(s), got {images.dtype} {images.shape}")


def dct_features_batch(images: np.ndarray, params: DCTParams = DEFAULT_PARAMS) -> np.ndarray:
    _check(images, 4)
    y = luminance(images)
    blocks = [
        block_stats_batch(level, params.block, params.eps) for level in pyramid(y, params.levels)
    ]
    radial = radial_spectrum_batch(y, params.radial_bins, params.eps)
    out = np.concatenate([*blocks, radial], axis=1)
    if not np.isfinite(out).all():
        raise ValueError("non-finite DCT features")
    return out.astype(np.float32)


def dct_features(image: np.ndarray, params: DCTParams = DEFAULT_PARAMS) -> np.ndarray:
    _check(image, 3)
    y = luminance(image)
    blocks = [
        block_stats_batch(level[None], params.block, params.eps)[0]
        for level in pyramid(y, params.levels)
    ]
    radial = radial_spectrum_batch(y[None], params.radial_bins, params.eps)[0]
    return np.concatenate([*blocks, radial])


def feature_names(params: DCTParams = DEFAULT_PARAMS) -> list[str]:
    ac = [(u, v) for u in range(params.block) for v in range(params.block)][1:]
    names = [
        f"s{s}_{stat}_u{u}v{v}"
        for s in range(params.levels)
        for stat in ("mean", "std")
        for u, v in ac
    ]
    return names + [f"radial_{k:02d}" for k in range(params.radial_bins)]
