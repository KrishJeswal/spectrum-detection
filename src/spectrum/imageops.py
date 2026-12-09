import io

import numpy as np
from PIL import Image

from spectrum.config import Condition

VIT_SIZE = 224


def encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    # 4:2:0 baseline as in both source datasets (S1); default (unoptimised) Huffman
    # tables. Quantisation tables depend only on `quality`.
    img.save(buf, format="JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
    return buf.getvalue()


def degrade(img: Image.Image, cond: Condition) -> np.ndarray:
    if img.width != img.height:
        raise ValueError(f"expected a square image, got {img.width}x{img.height}")
    if img.width < cond.resolution:
        raise ValueError(f"refusing to upsample {img.width}px to {cond.resolution}px")
    small = img.convert("RGB").resize((cond.resolution, cond.resolution), Image.Resampling.BOX)
    if cond.jpeg_quality is None:
        return np.array(small)
    with Image.open(io.BytesIO(encode_jpeg(small, cond.jpeg_quality))) as decoded:
        return np.array(decoded.convert("RGB"))


def to_vit_input(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {arr.dtype} {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expected a square array, got {arr.shape[0]}x{arr.shape[1]}")
    if arr.shape[0] > VIT_SIZE:
        raise ValueError(f"refusing to downsample {arr.shape[0]}px to {VIT_SIZE}px")
    up = Image.fromarray(arr, "RGB").resize((VIT_SIZE, VIT_SIZE), Image.Resampling.BICUBIC)
    return np.array(up)


def to_square_source(img: Image.Image, size: int) -> Image.Image:
    rgb = img.convert("RGB")
    side = min(rgb.size)
    left, top = (rgb.width - side) // 2, (rgb.height - side) // 2
    square = rgb.crop((left, top, left + side, top + side))
    if side <= size:
        return square
    return square.resize((size, size), Image.Resampling.BOX)
