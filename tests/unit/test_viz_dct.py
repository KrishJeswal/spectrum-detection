import csv

import numpy as np
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.features.extract import extract_dct
from spectrum.features.store import FeatureError
from spectrum.viz.dct import ac_grid, dct_figures, radial_profile

runner = CliRunner()


def test_radial_profile_means_sds_and_difference():
    feats = np.zeros((4, 442), dtype=np.float32)
    feats[:, 378:] = np.array([[1.0], [3.0], [10.0], [14.0]])
    labels = np.array([0, 0, 1, 1])
    prof = radial_profile(feats, labels)
    np.testing.assert_allclose(prof["real_mean"], 2.0)
    np.testing.assert_allclose(prof["real_sd"], 1.0)
    np.testing.assert_allclose(prof["fake_mean"], 12.0)
    np.testing.assert_allclose(prof["diff"], 10.0)
    assert prof["real_mean"].shape == (64,)


def test_ac_grid_places_coefficients_row_major_with_dc_blank():
    feats = np.zeros((2, 442), dtype=np.float32)
    feats[0, :63] = np.arange(63)
    feats[1, :63] = np.arange(63) + 2
    real, fake = ac_grid(feats, np.array([0, 1]), level=0)
    assert np.isnan(real[0, 0])
    assert real[0, 1] == 0
    assert real[1, 0] == 7
    assert real[7, 7] == 62
    np.testing.assert_allclose(fake[1:, :] - real[1:, :], 2)


def test_ac_grid_reads_the_requested_level():
    feats = np.zeros((2, 442), dtype=np.float32)
    feats[:, 126:189] = 5.0
    real, _ = ac_grid(feats, np.array([0, 1]), level=1)
    assert real[3, 3] == 5.0


@pytest.fixture
def dct_done(make_pipeline):
    cfg, df, images, cfg_path = make_pipeline(resolutions=[32], jpeg_qualities=["none", 75])
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    return cfg, df, images, cfg_path


def test_dct_figures_write_pngs_and_table_views(dct_done, tmp_path):
    cfg, df, images, _ = dct_done
    out = tmp_path / "figs"
    paths = dct_figures(cfg.paths.features, images, df, cfg.conditions, out, split="train")
    names = sorted(p.name for p in paths)
    assert names == ["dct_ac_r32.csv", "dct_ac_r32.png", "dct_radial_r32.csv", "dct_radial_r32.png"]
    assert all(p.stat().st_size > 0 for p in paths)
    with (out / "dct_radial_r32.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64 * 2
    assert {r["condition"] for r in rows} == {"r32_qnone", "r32_q75"}
    with (out / "dct_ac_r32.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 63 * 2


def test_dct_figures_require_valid_features(make_pipeline, tmp_path):
    cfg, df, images, _ = make_pipeline(resolutions=[32], jpeg_qualities=["none"])
    with pytest.raises(FeatureError, match="not extracted"):
        dct_figures(cfg.paths.features, images, df, cfg.conditions, tmp_path)


def test_cli_report_dct(dct_done):
    cfg, _, _, cfg_path = dct_done
    result = runner.invoke(app, ["-c", str(cfg_path), "report", "dct"])
    assert result.exit_code == 0, result.output
    assert (cfg.paths.results / "figures" / "dct_radial_r32.png").exists()


@pytest.mark.parametrize("split", ["tran", "nope"])
def test_unknown_split_is_rejected(dct_done, tmp_path, split):
    cfg, df, images, _ = dct_done
    with pytest.raises(ValueError, match="split"):
        dct_figures(cfg.paths.features, images, df, cfg.conditions, tmp_path, split=split)
    assert not list(tmp_path.glob("*.png"))


def test_does_not_switch_the_global_matplotlib_backend(dct_done, tmp_path):
    import matplotlib

    matplotlib.use("svg")
    before = matplotlib.get_backend()
    cfg, df, images, _ = dct_done
    dct_figures(cfg.paths.features, images, df, cfg.conditions, tmp_path)
    assert matplotlib.get_backend() == before


def test_profiles_follow_params():
    from spectrum.features.dct import DCTParams

    params = DCTParams(block=4, radial_bins=8)
    feats = np.zeros((2, params.dim), dtype=np.float32)
    feats[1, :15] = 1.0
    feats[1, -8:] = 2.0
    real, fake = ac_grid(feats, np.array([0, 1]), level=0, params=params)
    assert real.shape == (4, 4)
    assert fake[0, 1] == 1.0
    prof = radial_profile(feats, np.array([0, 1]), params=params)
    np.testing.assert_allclose(prof["diff"], 2.0)
    assert prof["diff"].shape == (8,)
