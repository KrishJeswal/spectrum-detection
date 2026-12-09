import json

import numpy as np
import polars as pl
import pytest
import timm
import torch
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.config import load_config
from spectrum.eval import run as run_mod
from spectrum.eval.metrics import auc
from spectrum.eval.run import (
    EVAL_SETS,
    FEATURE_SETS,
    EvalError,
    Split,
    cache_path,
    eval_dir,
    load_feature_set,
    run_eval,
)
from spectrum.features.extract import extract_dct, extract_vit
from spectrum.features.registry import VIT_MODELS
from spectrum.features.store import FeatureError, expected_extractor, source_hash, write_features
from spectrum.features.vit import normalisation

runner = CliRunner()
SIZES = {"n_train": 28, "n_val": 12, "n_test": 16, "n_xtest": 20}


def standin(branch, device):
    torch.manual_seed(0 if branch == "clip" else 1)
    model = timm.create_model(
        "vit_tiny_patch16_224", pretrained=False, depth=1, embed_dim=768, num_heads=12
    ).eval()
    mean, std = normalisation(model)
    return model, mean, std, {"model": VIT_MODELS[branch], "device": device}


@pytest.fixture
def evaluated(make_pipeline):
    cfg, df, images, cfg_path = make_pipeline(
        resolutions=[32], jpeg_qualities=["none", 75], **SIZES
    )
    text = cfg_path.read_text(encoding="utf-8")
    text = text.replace("seeds: [0]", "seeds: [0, 1]").replace("lr_C: [1]", "lr_C: [0.01, 1]")
    cfg_path.write_text(text, encoding="utf-8")
    cfg = load_config(cfg_path)
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    for branch in ("clip", "imagenet"):
        extract_vit(
            cfg.paths.features, images, df, branch, cfg.conditions, "cpu", 16, loader=standin
        )
    return cfg, df, cfg_path


def test_full_grid_rows_and_columns(evaluated, tmp_path):
    cfg, df, _ = evaluated
    out, _ = run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    assert out.height == 2 * len(FEATURE_SETS) * 2 * 2 * len(EVAL_SETS)
    assert (
        out.select("condition", "feature_set", "head", "seed", "eval_set").n_unique() == out.height
    )
    for m in ("auc", "eer", "acc"):
        assert (out[f"{m}_lo"] <= out[m] + 1e-12).all()
        assert (out[m] <= out[f"{m}_hi"] + 1e-12).all()
    split = Split.of(df)
    for s in EVAL_SETS:
        assert (out.filter(pl.col("eval_set") == s)["n"] == len(split.rows[s])).all()
    assert pl.read_parquet(cfg.paths.results / "metrics.parquet").equals(out)
    assert set(out["jpeg_quality"].to_list()) == {None, 75}


def test_metrics_match_the_cached_scores(evaluated, tmp_path):
    cfg, df, _ = evaluated
    out, _ = run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    split = Split.of(df)
    cond = cfg.conditions[1]
    with np.load(cache_path(eval_dir(cfg), cond, "dct+clip", "mlp", 1)) as z:
        scores = z["xtest"]
    row = out.filter(
        (pl.col("condition") == cond.id)
        & (pl.col("feature_set") == "dct+clip")
        & (pl.col("head") == "mlp")
        & (pl.col("seed") == 1)
        & (pl.col("eval_set") == "xtest")
    )
    assert row["auc"].item() == pytest.approx(auc(split.labels[split.rows["xtest"]], scores))


def test_lr_is_shared_across_seeds_and_mlp_is_not(evaluated, tmp_path):
    cfg, df, _ = evaluated
    out, _ = run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    point = out.filter(pl.col("eval_set") == "test").pivot(
        on="seed", index=["condition", "feature_set", "head"], values="auc"
    )
    lr = point.filter(pl.col("head") == "lr")
    assert (lr["0"] == lr["1"]).all()
    mlp = point.filter(pl.col("head") == "mlp")
    assert (mlp["0"] != mlp["1"]).any()


def test_rerun_reuses_the_cache_and_reproduces_metrics(evaluated, tmp_path):
    cfg, df, _ = evaluated
    first, _ = run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    lines: list[str] = []
    second, run_dir = run_eval(cfg, df, repo_root=tmp_path, log=lines.append)
    assert lines
    assert all(line.endswith("(cached)") for line in lines)
    assert second.equals(first)
    logged = [
        json.loads(x) for x in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(e["cached"] for e in logged)


def test_changed_features_invalidate_the_cache(evaluated, tmp_path):
    cfg, df, _ = evaluated
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], repo_root=tmp_path, log=lambda _: None)
    images = cfg.paths.processed / "images"
    cond = cfg.conditions[0]
    x = load_feature_set(cfg.paths.features, images, df, cond, "dct") * np.float32(1.01)
    write_features(
        cfg.paths.features,
        "dct",
        cond,
        x,
        df,
        images,
        expected_extractor("dct"),
        source_array_sha256=source_hash(images, cond, df),
    )
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], repo_root=tmp_path, log=lines.append)
    fresh = [line for line in lines if not line.endswith("(cached)")]
    assert fresh
    assert all(line.startswith(cfg.conditions[0].id) for line in fresh)


def test_run_folder_records_config_git_and_log(evaluated, tmp_path):
    cfg, df, _ = evaluated
    out, run_dir = run_eval(cfg, df, feature_sets=["dct"], repo_root=tmp_path, log=lambda _: None)
    assert run_dir.parent == cfg.paths.results / "runs"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["eval"]["seeds"] == [0, 1]
    git = json.loads((run_dir / "git.json").read_text(encoding="utf-8"))
    assert set(git) == {"sha", "dirty"}
    log = (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2 * 2 * 2
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["rows"] == out.height
    assert "scikit-learn" in summary["versions"]
    _, again = run_eval(cfg, df, feature_sets=["dct"], repo_root=tmp_path, log=lambda _: None)
    assert again != run_dir


def test_fusion_concatenates_dct_then_clip(evaluated):
    cfg, df, _ = evaluated
    images = cfg.paths.processed / "images"
    cond = cfg.conditions[0]
    fused = load_feature_set(cfg.paths.features, images, df, cond, "dct+clip")
    assert fused.shape == (df.height, 442 + 768)
    np.testing.assert_array_equal(
        fused[:, :442], load_feature_set(cfg.paths.features, images, df, cond, "dct")
    )


def test_unknown_feature_set_or_head(evaluated, tmp_path):
    cfg, df, _ = evaluated
    with pytest.raises(EvalError, match="unknown"):
        run_eval(cfg, df, feature_sets=["dino"], repo_root=tmp_path)
    with pytest.raises(EvalError, match="unknown"):
        run_eval(cfg, df, heads=["svm"], repo_root=tmp_path)


def test_missing_features_are_refused(make_pipeline, tmp_path):
    cfg, df, _, _ = make_pipeline(resolutions=[32], jpeg_qualities=["none"], **SIZES)
    with pytest.raises(FeatureError, match="not extracted"):
        run_eval(cfg, df, feature_sets=["dct"], repo_root=tmp_path, log=lambda _: None)


def test_split_requires_every_split(evaluated):
    _, df, _ = evaluated
    with pytest.raises(EvalError, match="xtest"):
        Split.of(df.filter(pl.col("split") != "xtest"))


def test_cli_eval_run(evaluated, monkeypatch):
    cfg, _, cfg_path = evaluated
    monkeypatch.setattr(run_mod, "FEATURE_SETS", {"dct": ("dct",)})
    out = runner.invoke(app, ["-c", str(cfg_path), "eval", "run"])
    assert out.exit_code == 0, out.output
    assert "metrics.parquet" in out.output
    assert pl.read_parquet(cfg.paths.results / "metrics.parquet").height == 2 * 2 * 2 * 2
