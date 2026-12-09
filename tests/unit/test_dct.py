import numpy as np
import pytest
from scipy.fft import dctn

from spectrum.features.dct import (
    DCT_DIM,
    DCTParams,
    block_stats,
    dct_features,
    dct_features_batch,
    feature_names,
    luminance,
    pyramid,
    radial_spectrum,
)


def rgb(seed: int, r: int = 32, n: int | None = None) -> np.ndarray:
    shape = (r, r, 3) if n is None else (n, r, r, 3)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def naive_block_stats(y: np.ndarray, eps: float) -> np.ndarray:
    logs = []
    for i in range(0, y.shape[0], 8):
        for j in range(0, y.shape[1], 8):
            c = np.asarray(dctn(y[i : i + 8, j : j + 8], type=2, norm="ortho"))
            logs.append(
                [np.log(abs(c[u, v]) + eps) for u in range(8) for v in range(8) if (u, v) != (0, 0)]
            )
    a = np.array(logs)
    return np.concatenate([a.mean(axis=0), a.std(axis=0)])


def naive_radial(y: np.ndarray, bins: int, eps: float) -> np.ndarray:
    c = np.log(np.abs(np.asarray(dctn(y, type=2, norm="ortho"))) + eps)
    h, w = y.shape
    rmax = np.hypot(h - 1, w - 1)
    acc = [[] for _ in range(bins)]
    for u in range(h):
        for v in range(w):
            k = min(int(np.hypot(u, v) / (rmax + 1e-9) * bins), bins - 1)
            acc[k].append(c[u, v])
    vals = np.array([np.mean(a) if a else np.nan for a in acc])
    ok = ~np.isnan(vals)
    return np.interp(np.arange(bins), np.flatnonzero(ok), vals[ok])


def test_dimension_constant():
    assert DCT_DIM == 442
    assert DCTParams() == DCTParams(block=8, eps=1.0, radial_bins=64, levels=3)


def test_luminance_is_bt601_float():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]]], dtype=np.uint8)
    y = luminance(img)
    assert y.dtype == np.float64
    np.testing.assert_allclose(
        y[0], [0.299 * 255, 0.587 * 255, 0.114 * 255, 0.299 * 10 + 0.587 * 20 + 0.114 * 30]
    )


def test_pyramid_halves_by_exact_block_means():
    y = luminance(rgb(1, 32))
    levels = pyramid(y, 3)
    assert [lv.shape for lv in levels] == [(32, 32), (16, 16), (8, 8)]
    np.testing.assert_allclose(levels[1][3, 5], y[6:8, 10:12].mean())
    np.testing.assert_allclose(levels[2], y.reshape(8, 4, 8, 4).mean(axis=(1, 3)))


def test_pyramid_rejects_odd_sizes():
    with pytest.raises(ValueError, match="divisible"):
        pyramid(np.zeros((34, 34)), 3)


@pytest.mark.parametrize("eps", [1.0, 1e-8])
def test_block_stats_match_naive_loop(eps):
    y = luminance(rgb(2, 32))
    np.testing.assert_allclose(
        block_stats(y, 8, eps), naive_block_stats(y, eps), rtol=1e-10, atol=1e-10
    )


def test_block_stats_shape_and_single_block_std_zero():
    y = luminance(rgb(3, 8))
    stats = block_stats(y, 8, 1.0)
    assert stats.shape == (126,)
    assert np.all(stats[63:] == 0)


def test_block_stats_requires_multiple_of_block():
    with pytest.raises(ValueError, match="divisible by block size 8"):
        block_stats(np.zeros((225, 224)), 8, 1.0)


@pytest.mark.parametrize(("r", "bins"), [(32, 64), (64, 64), (16, 64)])
def test_radial_matches_naive_binning(r, bins):
    y = luminance(rgb(4, r))
    np.testing.assert_allclose(
        radial_spectrum(y, bins, 1.0), naive_radial(y, bins, 1.0), rtol=1e-10, atol=1e-10
    )


def test_radial_empty_bins_are_interpolated_not_nan():
    small = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    feats = radial_spectrum(small, 64, 1.0)
    assert feats.shape == (64,)
    assert np.all(np.isfinite(feats))


@pytest.mark.parametrize("r", [32, 64, 128])
def test_full_vector_shape_order_and_scales(r):
    img = rgb(5, r)
    vec = dct_features(img)
    assert vec.shape == (442,)
    assert np.all(np.isfinite(vec))
    y = luminance(img)
    for k, level in enumerate(pyramid(y, 3)):
        np.testing.assert_array_equal(vec[k * 126 : (k + 1) * 126], block_stats(level, 8, 1.0))
    np.testing.assert_array_equal(vec[378:], radial_spectrum(y, 64, 1.0))


def test_deterministic():
    img = rgb(7, 64)
    np.testing.assert_array_equal(dct_features(img), dct_features(img))


def test_constant_image_has_zero_block_stats_with_eps_one():
    vec = dct_features(np.full((32, 32, 3), 128, dtype=np.uint8))
    np.testing.assert_allclose(vec[:378], 0, atol=1e-12)
    assert np.all(np.isfinite(vec))


def test_batch_equals_single_image_loop():
    imgs = rgb(8, 32, n=5)
    batch = dct_features_batch(imgs)
    assert batch.shape == (5, 442)
    assert batch.dtype == np.float32
    for i in range(5):
        np.testing.assert_allclose(batch[i], dct_features(imgs[i]), rtol=1e-6, atol=1e-6)


def test_custom_params_change_the_result():
    img = rgb(9, 32)
    assert not np.array_equal(dct_features(img), dct_features(img, DCTParams(eps=1e-8)))


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((32, 32), np.uint8),
        np.zeros((32, 32, 4), np.uint8),
        np.zeros((32, 16, 3), np.uint8),
        np.zeros((32, 32, 3)),
    ],
    ids=["2d", "4ch", "nonsquare", "float"],
)
def test_rejects_bad_images(bad):
    with pytest.raises(ValueError, match="RGB"):
        dct_features(bad)


def test_feature_names_follow_the_index_map():
    names = feature_names()
    assert len(names) == 442
    assert names[0] == "s0_mean_u0v1"
    assert names[62] == "s0_mean_u7v7"
    assert names[63] == "s0_std_u0v1"
    assert names[126] == "s1_mean_u0v1"
    assert names[252] == "s2_mean_u0v1"
    assert names[378] == "radial_00"
    assert names[441] == "radial_63"
