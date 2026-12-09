import json

import numpy as np
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.data.degrade import load_condition
from spectrum.features.dct import DCTParams, dct_features_batch
from spectrum.features.extract import chunk_rows, extract_dct, log_path
from spectrum.features.store import FeatureError, feature_path, feature_sidecar, validate_features

runner = CliRunner()


@pytest.fixture
def dct_pipeline(make_pipeline):
    # The DCT pyramid needs r divisible by 32 (8x8 blocks at r/4).
    return make_pipeline(resolutions=[32], jpeg_qualities=["none", 75, 50])


def run(cfg, df, images, **kw):
    kw.setdefault("conditions", cfg.conditions)
    return extract_dct(cfg.paths.features, images, df, **kw)


def test_writes_valid_features_equal_to_the_extractor(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    assert set(run(cfg, df, images).values()) == {"written"}
    for cond in cfg.conditions:
        assert validate_features(cfg.paths.features, "dct", cond, df, images) == []
        got = np.load(feature_path(cfg.paths.features, "dct", cond))
        ref = dct_features_batch(np.ascontiguousarray(load_condition(images, cond, df)))
        np.testing.assert_array_equal(got, ref)


def test_sidecar_records_dct_params(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    meta = json.loads(feature_sidecar(cfg.paths.features, "dct", cond).read_text())
    assert meta["dim"] == 442
    assert meta["extractor"]["model"] == "dct"
    assert meta["extractor"]["params"]["eps"] == 1.0
    assert meta["extractor"]["params"]["levels"] == 3


def test_chunking_does_not_change_features(dct_pipeline, tmp_path):
    cfg, df, images, _ = dct_pipeline
    cond = cfg.conditions[2]
    run(cfg, df, images, conditions=[cond], chunk=3)
    other = tmp_path / "f2"
    extract_dct(other, images, df, [cond], chunk=1024)
    np.testing.assert_array_equal(
        np.load(feature_path(cfg.paths.features, "dct", cond)),
        np.load(feature_path(other, "dct", cond)),
    )


def test_params_change_is_invalid_until_forced(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    other = DCTParams(eps=1e-8)
    with pytest.raises(FeatureError, match=r"extractor params.*--force"):
        run(cfg, df, images, conditions=[cond], params=other)
    assert run(cfg, df, images, conditions=[cond], params=other, force=True) == {cond.id: "written"}
    got = np.load(feature_path(cfg.paths.features, "dct", cond))
    ref = dct_features_batch(np.ascontiguousarray(load_condition(images, cond, df)), other)
    np.testing.assert_array_equal(got, ref)
    found = validate_features(cfg.paths.features, "dct", cond, df, images)
    assert "extractor params" in " ".join(found)


@pytest.mark.parametrize("chunk", [0, -1])
def test_chunk_must_be_positive(dct_pipeline, chunk):
    cfg, df, images, _ = dct_pipeline
    with pytest.raises(FeatureError, match="chunk"):
        run(cfg, df, images, conditions=[cfg.conditions[0]], chunk=chunk)


@pytest.mark.parametrize(
    ("r", "chunk", "rows"),
    [(32, 1024, 1024), (64, 1024, 1024), (128, 1024, 256), (128, 10, 10), (512, 1024, 16)],
)
def test_chunk_rows_bound_pixels_per_chunk(r, chunk, rows):
    assert chunk_rows(r, chunk) == rows


def test_cli_without_manifest_points_to_data_build(make_config, raw_tree):
    cfg_path = make_config(raw_tree)
    for args in (["features", "dct"], ["features", "vit", "--model", "clip"]):
        out = runner.invoke(app, ["-c", str(cfg_path), *args])
        assert out.exit_code == 2
        assert "spectrum data build" in out.output


def test_rerun_present_subset_and_log(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    first = cfg.conditions[:2]
    assert run(cfg, df, images, conditions=first) == {c.id: "written" for c in first}
    result = run(cfg, df, images)
    assert [result[c.id] for c in cfg.conditions] == ["present", "present", "written"]
    entries = [json.loads(x) for x in log_path(cfg.paths.features, "dct").read_text().splitlines()]
    assert [e["condition"] for e in entries] == [c.id for c in cfg.conditions]
    assert all(
        e["model"] == "dct" and e["device"] == "cpu" and e["rows"] == df.height for e in entries
    )


def test_invalid_existing_refused_without_force(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    feature_sidecar(cfg.paths.features, "dct", cond).write_text("{bad", encoding="utf-8")
    with pytest.raises(FeatureError, match=rf"{cond.id}.*--force"):
        run(cfg, df, images, conditions=[cond])
    assert run(cfg, df, images, conditions=[cond], force=True) == {cond.id: "written"}


def test_params_must_match_the_contract_dim(dct_pipeline):
    cfg, df, images, _ = dct_pipeline
    with pytest.raises(FeatureError, match="dim"):
        run(cfg, df, images, conditions=[cfg.conditions[0]], params=DCTParams(radial_bins=32))


def cli(cfg_path, *args):
    return runner.invoke(app, ["-c", str(cfg_path), "features", *args])


def test_cli_dct_then_validate(dct_pipeline):
    cfg, _, _, cfg_path = dct_pipeline
    out = cli(cfg_path, "dct")
    assert out.exit_code == 0, out.output
    assert out.output.count(": written") == len(cfg.conditions)
    assert (
        cli(cfg_path, "dct", "--cond", cfg.conditions[0].id).output.strip()
        == f"{cfg.conditions[0].id}: present"
    )
    assert cli(cfg_path, "validate", "dct").exit_code == 0
    assert cli(cfg_path, "dct", "--cond", "r9_q1").exit_code == 2


def test_resolution_too_small_for_the_pyramid_is_named(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match=r"multiple of 32.*r8_qnone"):
        extract_dct(cfg.paths.features, images, df, cfg.conditions)


def test_dct_path_does_not_import_torch():
    import subprocess
    import sys

    code = (
        "import sys; import spectrum.features.extract, spectrum.features.dct, spectrum.viz.dct;"
        "print('torch' in sys.modules, 'timm' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"
