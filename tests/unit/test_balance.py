import numpy as np
import pytest
from PIL import Image

from spectrum.data.balance import (
    AC3_MAX_GAP,
    balance_report,
    format_report,
    lap_mean,
    lap_mean_array,
    median_gap,
)


def s1_oracle(gray: np.ndarray) -> float:
    a = gray.astype(np.float64)
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap.mean())


def test_constant_image_is_zero():
    assert lap_mean_array(np.full((16, 16), 77, dtype=np.uint8)) == 0.0


def test_single_impulse():
    a = np.zeros((5, 5), dtype=np.uint8)
    a[2, 2] = 10
    # interior is 3x3: centre |4*10| = 40, four neighbours |-10| = 10 each
    assert lap_mean_array(a) == pytest.approx((40 + 4 * 10) / 9)


def test_matches_s1_formula_on_random_image():
    a = np.random.default_rng(0).integers(0, 256, (64, 48), dtype=np.uint8)
    assert lap_mean_array(a) == pytest.approx(s1_oracle(a), rel=1e-12)


def test_no_uint8_overflow_on_extremes():
    a = np.zeros((3, 3), dtype=np.uint8)
    a[1, 1] = 255
    assert lap_mean_array(a) == 1020.0


def test_rejects_non_2d_and_tiny():
    with pytest.raises(ValueError, match="2-D"):
        lap_mean_array(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="3x3"):
        lap_mean_array(np.zeros((2, 8), dtype=np.uint8))


def test_lap_mean_of_file_uses_grayscale(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "x.png")
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    assert lap_mean(tmp_path / "x.png") == lap_mean_array(gray)


def test_median_gap_is_relative_to_the_smaller_median():
    assert median_gap(10.0, 11.0) == pytest.approx(0.1)
    assert median_gap(11.0, 10.0) == pytest.approx(0.1)
    assert median_gap(5.0, 5.0) == 0.0


def test_median_gap_zero_medians():
    assert median_gap(0.0, 0.0) == 0.0
    assert median_gap(0.0, 1.0) == float("inf")


def test_report_per_split_rows_and_ac3_flag():
    splits = ["train"] * 4 + ["test"] * 4 + [None] * 2
    labels = [0, 0, 1, 1] * 2 + [0, 1]
    lap = [10, 12, 11, 13, 2, 30, 40, 50, 999, 999]
    rows = balance_report(splits, labels, lap, ac3_splits=("train", "test"))
    assert [r["split"] for r in rows] == ["train", "test"]
    train, test = rows
    assert train["n_real"] == train["n_fake"] == 2
    assert train["median_real"] == 11.0
    assert train["median_fake"] == 12.0
    assert train["gap"] == pytest.approx(1 / 11)
    assert train["ac3_pass"] is True
    assert test["share_noisy_real"] == 0.5
    assert test["share_noisy_fake"] == 1.0
    assert test["share_blurry_real"] == 0.5
    assert test["ac3_pass"] is False


def test_report_marks_non_ac3_splits_as_reported_only():
    rows = balance_report(["xtest", "xtest"], [0, 1], [1.0, 100.0], ac3_splits=("train",))
    assert rows[0]["ac3_pass"] is None


def test_report_rejects_missing_class():
    with pytest.raises(ValueError, match=r"train.*fake"):
        balance_report(["train"], [0], [1.0], ac3_splits=("train",))


def test_format_report_has_header_and_one_line_per_split():
    rows = balance_report(["train", "train"], [0, 1], [10.0, 11.0], ac3_splits=("train",))
    text = format_report(rows)
    lines = text.strip().splitlines()
    assert len(lines) == 2
    assert "split" in lines[0]
    assert "train" in lines[1]
    assert "PASS" in lines[1]


def test_threshold_constant():
    assert AC3_MAX_GAP == 0.15
