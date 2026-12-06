import io

import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from spectrum.config import Condition
from spectrum.imageops import degrade, encode_jpeg, to_vit_input

# ITU T.81 Annex K example tables, natural (row-major) order
LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip
CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
] + [99] * 32  # fmt: skip


def ijg_table(base: list[int], q: int) -> list[int]:
    scale = 5000 // q if q < 50 else 200 - 2 * q
    return [min(max((b * scale + 50) // 100, 1), 255) for b in base]


@pytest.fixture
def source() -> Image.Image:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:256, 0:256]
    base = np.stack([x, y, (x + y) // 2], axis=-1).astype(np.float64)
    noisy = base + rng.normal(0, 20, base.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "RGB")


@pytest.mark.parametrize("r", [32, 64, 128])
@pytest.mark.parametrize("q", [None, 90, 75, 50])
def test_degrade_shape_and_dtype(source, r, q):
    out = degrade(source, Condition(r, q))
    assert out.shape == (r, r, 3)
    assert out.dtype == np.uint8


@pytest.mark.parametrize("q", [None, 75])
def test_degrade_is_deterministic(source, q):
    a = degrade(source, Condition(64, q))
    b = degrade(source, Condition(64, q))
    assert np.array_equal(a, b)


def test_none_quality_is_exactly_box_resize(source):
    expected = np.asarray(source.resize((64, 64), Image.Resampling.BOX))
    assert np.array_equal(degrade(source, Condition(64, None)), expected)


def test_jpeg_quality_changes_pixels(source):
    clean = degrade(source, Condition(64, None))
    q50 = degrade(source, Condition(64, 50))
    assert not np.array_equal(clean, q50)


@pytest.mark.parametrize("q", [90, 75, 50])
def test_encoded_quantisation_tables_match_ijg_scaling(source, q):
    data = encode_jpeg(source.resize((64, 64), Image.Resampling.BOX), q)
    with Image.open(io.BytesIO(data)) as im:
        assert isinstance(im, JpegImagePlugin.JpegImageFile)
        tables = im.quantization
        assert list(tables[0]) == ijg_table(LUMA, q)
        assert list(tables[1]) == ijg_table(CHROMA, q)
        assert JpegImagePlugin.get_sampling(im) == 2
        assert not im.info.get("progressive")


def test_degrade_matches_decoded_encode(source):
    small = source.resize((32, 32), Image.Resampling.BOX)
    with Image.open(io.BytesIO(encode_jpeg(small, 75))) as im:
        expected = np.asarray(im.convert("RGB"))
    assert np.array_equal(degrade(source, Condition(32, 75)), expected)


def test_degrade_converts_non_rgb_input(source):
    out = degrade(source.convert("L"), Condition(32, None))
    assert out.shape == (32, 32, 3)


def test_degrade_rejects_non_square():
    with pytest.raises(ValueError, match="square"):
        degrade(Image.new("RGB", (256, 200)), Condition(64, None))


@pytest.mark.parametrize("r", [32, 64, 128])
def test_to_vit_input_is_bicubic_224(source, r):
    small = degrade(source, Condition(r, 75))
    out = to_vit_input(small)
    expected = np.asarray(Image.fromarray(small).resize((224, 224), Image.Resampling.BICUBIC))
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(out, expected)


def test_to_vit_input_rejects_wrong_shape():
    with pytest.raises(ValueError, match="uint8"):
        to_vit_input(np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        to_vit_input(np.zeros((32, 32, 3), dtype=np.float32))


def test_degrade_refuses_to_upsample():
    with pytest.raises(ValueError, match="upsample"):
        degrade(Image.new("RGB", (32, 32)), Condition(64, None))
