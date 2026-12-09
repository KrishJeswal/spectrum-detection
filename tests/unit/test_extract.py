import json

import numpy as np
import pytest
import timm
import torch
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.data.degrade import load_condition
from spectrum.data.degrade import sidecar_path as image_sidecar
from spectrum.features import extract as extract_mod
from spectrum.features import vit as vit_mod
from spectrum.features.extract import extract_vit, log_path
from spectrum.features.registry import VIT_MODELS
from spectrum.features.store import FeatureError, feature_path, feature_sidecar, validate_features
from spectrum.features.vit import extract, normalisation

runner = CliRunner()


def standin_loader(calls: list[str] | None = None):
    def load(branch: str, device: str):
        if calls is not None:
            calls.append(branch)
        torch.manual_seed(0)
        model = timm.create_model(
            "vit_tiny_patch16_224", pretrained=False, depth=1, embed_dim=768, num_heads=12
        ).eval()
        mean, std = normalisation(model)
        return model, mean, std, {"model": VIT_MODELS[branch], "device": device}

    return load


def run(cfg, df, images, **kw):
    kw.setdefault("conditions", cfg.conditions)
    kw.setdefault("loader", standin_loader())
    kw.setdefault("device", "cpu")
    kw.setdefault("batch_size", 8)
    return extract_vit(cfg.paths.features, images, df, "clip", **kw)


def test_writes_every_condition_and_validates(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    assert set(run(cfg, df, images).values()) == {"written"}
    for cond in cfg.conditions:
        assert validate_features(cfg.paths.features, "clip", cond, df, images) == []
        meta = json.loads(
            feature_sidecar(cfg.paths.features, "clip", cond).read_text(encoding="utf-8")
        )
        assert meta["extractor"]["model"] == VIT_MODELS["clip"]
        assert meta["extractor"]["batch_size"] == 8


def test_rows_align_with_the_image_arrays(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond = cfg.conditions[1]
    run(cfg, df, images, conditions=[cond])
    model, mean, std, _ = standin_loader()("clip", "cpu")
    ref = extract(model, load_condition(images, cond, df), mean, std, "cpu", batch_size=8)
    got = np.load(feature_path(cfg.paths.features, "clip", cond))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_rerun_skips_and_does_not_load_the_model(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    run(cfg, df, images)
    calls: list[str] = []
    assert set(run(cfg, df, images, loader=standin_loader(calls)).values()) == {"present"}
    assert calls == []


def test_subset_then_rest(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    first = cfg.conditions[:2]
    assert run(cfg, df, images, conditions=first) == {c.id: "written" for c in first}
    calls: list[str] = []
    result = run(cfg, df, images, loader=standin_loader(calls))
    assert [result[c.id] for c in cfg.conditions] == ["present", "present", "written", "written"]
    assert calls == ["clip"]


def test_interrupted_run_keeps_finished_conditions_and_resumes(pipeline_outputs, monkeypatch):
    cfg, df, images = pipeline_outputs
    real = vit_mod.extract
    calls = 0

    def dies_on_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("killed")
        return real(*args, **kwargs)

    monkeypatch.setattr(vit_mod, "extract", dies_on_second)
    with pytest.raises(RuntimeError, match="killed"):
        run(cfg, df, images)
    first, second = cfg.conditions[:2]
    assert validate_features(cfg.paths.features, "clip", first, df, images) == []
    assert validate_features(cfg.paths.features, "clip", second, df, images) == ["not extracted"]
    assert sorted(p.name for p in (cfg.paths.features / "clip").iterdir()) == [
        "extract_log.jsonl", f"{first.id}.json", f"{first.id}.npy",
    ]  # fmt: skip

    monkeypatch.undo()
    result = run(cfg, df, images)
    assert [result[c.id] for c in cfg.conditions] == ["present", "written", "written", "written"]
    lines = log_path(cfg.paths.features, "clip").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["condition"] for x in lines] == [c.id for c in cfg.conditions]


def test_images_rebuilt_during_extraction_are_refused(pipeline_outputs, monkeypatch):
    cfg, df, images = pipeline_outputs
    cond = cfg.conditions[0]
    real = vit_mod.extract

    def rebuilt_midway(*args, **kwargs):
        sc = image_sidecar(images, cond)
        meta = json.loads(sc.read_text(encoding="utf-8"))
        meta["array_sha256"] = "f" * 64
        sc.write_text(json.dumps(meta), encoding="utf-8")
        return real(*args, **kwargs)

    monkeypatch.setattr(vit_mod, "extract", rebuilt_midway)
    with pytest.raises(FeatureError, match="changed during extraction"):
        run(cfg, df, images, conditions=[cond])
    assert validate_features(cfg.paths.features, "clip", cond, df, images) == ["not extracted"]


def test_invalid_existing_features_refused_without_force(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    cond = cfg.conditions[0]
    run(cfg, df, images, conditions=[cond])
    feature_sidecar(cfg.paths.features, "clip", cond).write_text("{bad", encoding="utf-8")
    with pytest.raises(FeatureError, match=rf"{cond.id}.*--force"):
        run(cfg, df, images, conditions=[cond])
    assert run(cfg, df, images, conditions=[cond], force=True) == {cond.id: "written"}
    assert validate_features(cfg.paths.features, "clip", cond, df, images) == []


def test_stale_images_cannot_be_forced_through(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match="images"):
        run(cfg, df.reverse(), images, conditions=[cfg.conditions[0]], force=True)


def test_run_log_records_timing(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    run(cfg, df, images, conditions=cfg.conditions[:2])
    lines = log_path(cfg.paths.features, "clip").read_text(encoding="utf-8").splitlines()
    entries = [json.loads(x) for x in lines]
    assert [e["condition"] for e in entries] == [c.id for c in cfg.conditions[:2]]
    for e in entries:
        assert e["rows"] == df.height
        assert e["seconds"] > 0
        assert e["images_per_s"] > 0
        assert e["device"] == "cpu"
        assert e["model"] == VIT_MODELS["clip"]


def test_rejects_non_vit_branch(pipeline_outputs):
    cfg, df, images = pipeline_outputs
    with pytest.raises(FeatureError, match="branch"):
        extract_vit(cfg.paths.features, images, df, "dct", cfg.conditions, "cpu")


def cli(cfg_path, *args):
    return runner.invoke(app, ["-c", str(cfg_path), "features", *args])


def test_cli_extract_then_validate(pipeline_outputs, make_config, raw_tree, monkeypatch):
    cfg, _, _ = pipeline_outputs
    monkeypatch.setattr(extract_mod, "load_model", standin_loader())
    cfg_path = make_config(raw_tree)
    first = cli(cfg_path, "vit", "--model", "imagenet", "--device", "cpu", "--batch-size", "8")
    assert first.exit_code == 0, first.output
    assert first.output.count(": written") == len(cfg.conditions)
    cid = cfg.conditions[0].id
    again = cli(cfg_path, "vit", "--model", "imagenet", "--cond", cid, "--cond", cid)
    assert again.output.strip() == f"{cid}: present"
    assert cli(cfg_path, "validate", "imagenet").exit_code == 0


def test_cli_errors(pipeline_outputs, make_config, raw_tree, monkeypatch):
    monkeypatch.setattr(extract_mod, "load_model", standin_loader())
    cfg_path = make_config(raw_tree)
    assert cli(cfg_path, "vit", "--model", "dct").exit_code == 2
    assert cli(cfg_path, "vit", "--model", "clip", "--cond", "r9_q1").exit_code == 2
    assert cli(cfg_path, "vit", "--model", "clip", "--device", "tpu").exit_code == 2
