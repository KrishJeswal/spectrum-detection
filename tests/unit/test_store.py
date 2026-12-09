import json

import numpy as np
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.data.degrade import sidecar_path as image_sidecar
from spectrum.data.manifest import id_hash
from spectrum.features.dct import DEFAULT_PARAMS
from spectrum.features.registry import VIT_MODELS
from spectrum.features.store import (
    BRANCH_DIMS,
    FeatureError,
    expected_extractor,
    feature_path,
    feature_sidecar,
    load_features,
    source_hash,
    validate_features,
    write_features,
)

runner = CliRunner()


def extractor(branch: str) -> dict:
    return {**expected_extractor(branch), "batch_size": 1}


def feats(n: int, dim: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def write(cfg, df, images, branch="clip", cond=None, arr=None):
    cond = cond or cfg.conditions[0]
    arr = feats(df.height, BRANCH_DIMS[branch]) if arr is None else arr
    write_features(
        cfg.paths.features,
        branch,
        cond,
        arr,
        df,
        images,
        extractor(branch),
        source_array_sha256=source_hash(images, cond, df),
    )
    return cond, arr


def test_branch_dims():
    assert BRANCH_DIMS == {"clip": 768, "imagenet": 768, "dct": 442}


def test_write_then_validate_and_load(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, arr = write(cfg, df, images)
    assert validate_features(cfg.paths.features, "clip", cond, df, images) == []
    loaded = load_features(cfg.paths.features, "clip", cond, df, images)
    assert isinstance(loaded, np.memmap)
    assert np.array_equal(loaded, arr)
    assert not loaded.flags.writeable


def test_sidecar_carries_both_bindings(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images, branch="dct")
    meta = json.loads(feature_sidecar(cfg.paths.features, "dct", cond).read_text(encoding="utf-8"))
    image_meta = json.loads(image_sidecar(images, cond).read_text(encoding="utf-8"))
    assert meta["branch"] == "dct"
    assert meta["dim"] == 442
    assert meta["manifest_sha256"] == id_hash(df["image_id"])
    assert meta["source_array_sha256"] == image_meta["array_sha256"]
    assert meta["extractor"] == extractor("dct")
    assert isinstance(meta["created_at"], str)
    assert not list(feature_path(cfg.paths.features, "dct", cond).parent.glob("*.tmp"))


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda n: feats(n - 1, 768), "rows"),
        (lambda n: feats(n, 767), "dim"),
        (lambda n: feats(n, 768).astype(np.float64), "float32"),
        (lambda n: np.full((n, 768), np.nan, dtype=np.float32), "finite"),
        (lambda n: np.full((n, 768), np.inf, dtype=np.float32), "finite"),
        (lambda n: feats(n, 768)[:, :, None], "2-D"),
    ],
    ids=["rows", "dim", "dtype", "nan", "inf", "ndim"],
)
def test_write_rejects_bad_arrays(pipeline_outputs, make, match):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match=match):
        write(cfg, df, images, arr=make(df.height))
    assert not feature_path(cfg.paths.features, "clip", cfg.conditions[0]).exists()


def test_write_rejects_unknown_branch(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match="branch"):
        write_features(
            cfg.paths.features,
            "dino",
            cfg.conditions[0],
            feats(df.height, 768),
            df,
            images,
            extractor("clip"),
            source_array_sha256=source_hash(images, cfg.conditions[0], df),
        )


def test_write_refuses_when_images_are_not_current(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match="images"):
        write(cfg, df.reverse(), images)


def problems(cfg, df, images, cond, branch="clip"):
    return " | ".join(validate_features(cfg.paths.features, branch, cond, df, images))


def test_validate_missing(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    assert "not extracted" in problems(cfg, df, images, cfg.conditions[0])


def test_validate_wrong_manifest(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    assert "manifest" in problems(cfg, df.reverse(), images, cond)


def test_validate_source_images_changed(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    sc = image_sidecar(images, cond)
    meta = json.loads(sc.read_text(encoding="utf-8"))
    meta["array_sha256"] = "0" * 64
    sc.write_text(json.dumps(meta), encoding="utf-8")
    assert "source images changed" in problems(cfg, df, images, cond)


def test_validate_image_sidecar_without_array_hash(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    sc = image_sidecar(images, cond)
    meta = json.loads(sc.read_text(encoding="utf-8"))
    del meta["array_sha256"]
    sc.write_text(json.dumps(meta), encoding="utf-8")
    assert "not current" in problems(cfg, df, images, cond)
    with pytest.raises(FeatureError, match="array_sha256"):
        write(cfg, df, images, cond=cond)


def test_failed_rewrite_leaves_not_extracted_and_no_tmp(pipeline_outputs, monkeypatch):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)

    def disk_full(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(np, "save", disk_full)
    with pytest.raises(OSError, match="no space"):
        write(cfg, df, images, cond=cond, arr=feats(df.height, 768, seed=1))
    monkeypatch.undo()
    assert validate_features(cfg.paths.features, "clip", cond, df, images) == ["not extracted"]
    assert not list((cfg.paths.features / "clip").glob("*.tmp"))


def test_write_refuses_when_source_changed_during_extraction(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond = cfg.conditions[0]
    with pytest.raises(FeatureError, match="changed during extraction"):
        write_features(
            cfg.paths.features,
            "clip",
            cond,
            feats(df.height, 768),
            df,
            images,
            extractor("clip"),
            source_array_sha256="0" * 64,
        )
    assert validate_features(cfg.paths.features, "clip", cond, df, images) == ["not extracted"]


def test_validate_images_missing(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    image_sidecar(images, cond).unlink()
    assert "images" in problems(cfg, df, images, cond)


def test_validate_nan_written_after_the_fact(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    arr = np.load(feature_path(cfg.paths.features, "clip", cond), mmap_mode="r+")
    arr[df.height - 1, 5] = np.nan
    arr.flush()
    del arr
    assert "finite" in problems(cfg, df, images, cond)


@pytest.mark.parametrize(
    ("array", "match"),
    [
        (lambda n: np.zeros((n, 768), dtype=np.float64), "float32"),
        (lambda n: np.zeros((n, 10), dtype=np.float32), "shape"),
        (lambda n: np.zeros((n + 1, 768), dtype=np.float32), "shape"),
    ],
    ids=["dtype", "dim", "rows"],
)
def test_validate_tampered_array(pipeline_outputs, array, match):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    np.save(feature_path(cfg.paths.features, "clip", cond), array(df.height))
    assert match in problems(cfg, df, images, cond)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda m: m.pop("source_array_sha256"), "missing"),
        (lambda m: m.update(branch="dct"), "branch"),
        (lambda m: m.update(dim=10), "dim"),
    ],
    ids=["missing-field", "branch", "dim"],
)
def test_validate_sidecar_fields(pipeline_outputs, edit, match):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    sc = feature_sidecar(cfg.paths.features, "clip", cond)
    meta = json.loads(sc.read_text(encoding="utf-8"))
    edit(meta)
    sc.write_text(json.dumps(meta), encoding="utf-8")
    assert match in problems(cfg, df, images, cond)


def test_expected_extractor_identity():
    assert expected_extractor("clip") == {"model": VIT_MODELS["clip"]}
    assert expected_extractor("imagenet") == {"model": VIT_MODELS["imagenet"]}
    assert expected_extractor("dct") == {"model": "dct", "params": DEFAULT_PARAMS.as_dict()}


@pytest.mark.parametrize(
    ("branch", "edit", "match"),
    [
        ("clip", lambda e: e.update(model="standin"), "extractor model"),
        ("clip", lambda e: e.update(model=VIT_MODELS["imagenet"]), "extractor model"),
        ("dct", lambda e: e["params"].update(eps=1e-8), "extractor params"),
        ("dct", lambda e: e.pop("params"), "extractor params"),
    ],
    ids=["standin", "other-vit", "dct-eps", "dct-no-params"],
)
def test_validate_rejects_another_extractor(pipeline_outputs, branch, edit, match):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images, branch=branch)
    sc = feature_sidecar(cfg.paths.features, branch, cond)
    meta = json.loads(sc.read_text(encoding="utf-8"))
    edit(meta["extractor"])
    sc.write_text(json.dumps(meta), encoding="utf-8")
    assert match in problems(cfg, df, images, cond, branch)
    with pytest.raises(FeatureError, match=match):
        load_features(cfg.paths.features, branch, cond, df, images)


def test_validate_accepts_an_explicit_identity(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images, branch="dct")
    other = {"model": "dct", "params": {**DEFAULT_PARAMS.as_dict(), "eps": 1e-8}}
    found = validate_features(cfg.paths.features, "dct", cond, df, images, identity=other)
    assert "extractor params" in " ".join(found)


def test_validate_sidecar_extractor_not_an_object(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    sc = feature_sidecar(cfg.paths.features, "clip", cond)
    meta = json.loads(sc.read_text(encoding="utf-8"))
    meta["extractor"] = "vit"
    sc.write_text(json.dumps(meta), encoding="utf-8")
    assert "extractor" in problems(cfg, df, images, cond)


@pytest.mark.parametrize("content", ["{nope", "[]"])
def test_validate_unreadable_sidecar(pipeline_outputs, content):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images)
    feature_sidecar(cfg.paths.features, "clip", cond).write_text(content, encoding="utf-8")
    assert "sidecar" in problems(cfg, df, images, cond)


def test_load_raises_with_problems(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match="not extracted"):
        load_features(cfg.paths.features, "clip", cfg.conditions[0], df, images)


def cli(cfg_path, *args):
    return runner.invoke(app, ["-c", str(cfg_path), "features", "validate", *args])


def test_cli_validate_all_ok_then_one_broken(pipeline_outputs, make_config, raw_tree):
    cfg, df, images = pipeline_outputs
    for cond in cfg.conditions:
        write(cfg, df, images, branch="imagenet", cond=cond)
    cfg_path = make_config(raw_tree)
    ok = cli(cfg_path, "imagenet")
    assert ok.exit_code == 0, ok.output
    assert ok.output.count(": ok") == len(cfg.conditions)
    feature_path(cfg.paths.features, "imagenet", cfg.conditions[2]).unlink()
    bad = cli(cfg_path, "imagenet")
    assert bad.exit_code == 1
    assert f"{cfg.conditions[2].id}: " in bad.output
    assert bad.output.count(": ok") == len(cfg.conditions) - 1


def test_cli_validate_subset_and_errors(pipeline_outputs, make_config, raw_tree):
    cfg, df, images = pipeline_outputs
    cond, _ = write(cfg, df, images, branch="dct")
    cfg_path = make_config(raw_tree)
    one = cli(cfg_path, "dct", "--cond", cond.id)
    assert one.exit_code == 0
    assert one.output.strip() == f"{cond.id}: ok"
    assert cli(cfg_path, "dino").exit_code == 2
    assert cli(cfg_path, "dct", "--cond", "r9_q1").exit_code == 2
