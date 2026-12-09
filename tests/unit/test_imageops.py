import hashlib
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


@pytest.mark.parametrize("r", [32, 64, 128])
@pytest.mark.parametrize("q", [90, 75, 50])
def test_degrade_matches_decoded_encode(source, r, q):
    small = source.resize((r, r), Image.Resampling.BOX)
    with Image.open(io.BytesIO(encode_jpeg(small, q))) as im:
        expected = np.asarray(im.convert("RGB"))
    assert np.array_equal(degrade(source, Condition(r, q)), expected)


def test_quality_levels_give_different_pixels(source):
    outs = [degrade(source, Condition(64, q)).tobytes() for q in (90, 75, 50)]
    assert len(set(outs)) == 3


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


@pytest.mark.parametrize(
    "arr",
    [
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
        np.zeros((32, 32, 4), dtype=np.uint8),
    ],
)
def test_to_vit_input_rejects_wrong_dtype_or_channels(arr):
    with pytest.raises(ValueError, match="uint8"):
        to_vit_input(arr)


@pytest.mark.parametrize("shape", [(300, 100, 3), (64, 32, 3)])
def test_to_vit_input_rejects_non_square(shape):
    with pytest.raises(ValueError, match="square"):
        to_vit_input(np.zeros(shape, dtype=np.uint8))


def test_to_vit_input_rejects_larger_than_224():
    with pytest.raises(ValueError, match="downsample"):
        to_vit_input(np.zeros((256, 256, 3), dtype=np.uint8))


@pytest.mark.parametrize("q", [None, 75])
def test_outputs_are_writable(source, q):
    small = degrade(source, Condition(64, q))
    assert small.flags.writeable
    assert to_vit_input(small).flags.writeable


@pytest.mark.parametrize("r", [32, 64, 128])
def test_box_downsample_is_block_mean(source, r):
    f = 256 // r
    arr = np.asarray(source).astype(np.float64)
    block_mean = np.rint(arr.reshape(r, f, r, f, 3).mean(axis=(1, 3)))
    out = degrade(source, Condition(r, None)).astype(np.float64)
    assert np.abs(out - block_mean).max() <= 1


def test_degrade_refuses_to_upsample():
    with pytest.raises(ValueError, match="upsample"):
        degrade(Image.new("RGB", (32, 32)), Condition(64, None))


# Regression digests produced by Pillow 13.0.0 / libjpeg-turbo 3.2.0. A mismatch means the
# pixel pipeline changed (library upgrade or platform), so cached arrays are stale.
GOLDEN = {
    "r32_q50": "3dbf2849319cdfac8f59da501a5af6e682169a9566d126fbfb428241c7665f2c",
    "r64_q75": "3f542b8f84ffe0dc9351c8e9f19dc33552233421b540a7fc1b3adaccca1c44fb",
    "r128_q90": "db93dbe21ad3a8fd1a46e3cedfbb55729c602a106a6d0f625445611676cc0dc2",
    "r64_qnone": "a5fdbb7b0f1be0ace51e04852fb144b764c752f918d1b7cbfc9a992595cef1bb",
}
GOLDEN_VIT_R32_Q75 = "07f6602f6ed7cc8c4e99496e4db00dfb80008bf0e7484bd3e1895d2fba507162"


@pytest.fixture
def golden_source() -> Image.Image:
    y, x = np.mgrid[0:256, 0:256].astype(np.int64)
    channels = [(x * y) % 256, (x * 7 + y * 13) % 256, (x ^ y) * 3 % 256]
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8), "RGB")


@pytest.mark.parametrize(
    "cond", [Condition(32, 50), Condition(64, 75), Condition(128, 90), Condition(64, None)]
)
def test_degrade_output_matches_golden_digest(golden_source, cond):
    digest = hashlib.sha256(degrade(golden_source, cond).tobytes()).hexdigest()
    assert digest == GOLDEN[cond.id]


def test_to_vit_input_matches_golden_digest(golden_source):
    arr = to_vit_input(degrade(golden_source, Condition(32, 75)))
    assert hashlib.sha256(arr.tobytes()).hexdigest() == GOLDEN_VIT_R32_Q75


def test_to_square_source_center_crops_and_box_downsamples():
    from spectrum.imageops import to_square_source

    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, 50:350] = 200
    out = to_square_source(Image.fromarray(arr), 256)
    assert out.size == (256, 256)
    assert out.mode == "RGB"
    assert np.asarray(out).min() == 200


def test_to_square_source_never_upsamples():
    from spectrum.imageops import to_square_source

    small = Image.new("RGB", (120, 90), (10, 20, 30))
    out = to_square_source(small, 256)
    assert out.size == (90, 90)


def test_to_square_source_matches_box_resize_of_the_crop():
    from spectrum.imageops import to_square_source

    arr = np.random.default_rng(3).integers(0, 256, (512, 600, 3), dtype=np.uint8)
    crop = Image.fromarray(arr[:, 44:556])
    ref = crop.resize((256, 256), Image.Resampling.BOX)
    np.testing.assert_array_equal(
        np.asarray(to_square_source(Image.fromarray(arr), 256)), np.asarray(ref)
    )
