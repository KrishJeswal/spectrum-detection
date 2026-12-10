import json

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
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
from spectrum.features.store import FeatureError, expected_extractor, source_hash, write_features

runner = CliRunner()


def test_full_grid_rows_and_columns(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out, _ = run_eval(cfg, df, log=lambda _: None)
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


def test_metrics_match_the_cached_scores(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out, _ = run_eval(cfg, df, log=lambda _: None)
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


def test_lr_is_shared_across_seeds_and_mlp_is_not(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out, _ = run_eval(cfg, df, log=lambda _: None)
    point = out.filter(pl.col("eval_set") == "test").pivot(
        on="seed", index=["condition", "feature_set", "head"], values="auc"
    )
    lr = point.filter(pl.col("head") == "lr")
    assert (lr["0"] == lr["1"]).all()
    mlp = point.filter(pl.col("head") == "mlp")
    assert (mlp["0"] != mlp["1"]).any()


def test_rerun_reuses_the_cache_and_reproduces_metrics(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    first, _ = run_eval(cfg, df, log=lambda _: None)
    lines: list[str] = []
    second, run_dir = run_eval(cfg, df, log=lines.append)
    assert lines
    assert all(line.endswith("(cached)") for line in lines)
    assert second.equals(first)
    logged = [
        json.loads(x) for x in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(e["cached"] for e in logged)


def test_changed_features_invalidate_the_cache(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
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
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    fresh = [line for line in lines if not line.endswith("(cached)")]
    assert fresh
    assert all(line.startswith(cfg.conditions[0].id) for line in fresh)


def test_run_folder_records_config_git_and_log(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out, run_dir = run_eval(cfg, df, feature_sets=["dct"], log=lambda _: None)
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
    _, again = run_eval(cfg, df, feature_sets=["dct"], log=lambda _: None)
    assert again != run_dir


def test_fusion_concatenates_dct_then_clip(eval_pipeline):
    cfg, df, _ = eval_pipeline
    images = cfg.paths.processed / "images"
    cond = cfg.conditions[0]
    fused = load_feature_set(cfg.paths.features, images, df, cond, "dct+clip")
    assert fused.shape == (df.height, 442 + 768)
    np.testing.assert_array_equal(
        fused[:, :442], load_feature_set(cfg.paths.features, images, df, cond, "dct")
    )


def test_unknown_feature_set_or_head(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    with pytest.raises(EvalError, match="unknown"):
        run_eval(cfg, df, feature_sets=["dino"], repo_root=tmp_path)
    with pytest.raises(EvalError, match="unknown"):
        run_eval(cfg, df, heads=["svm"], repo_root=tmp_path)


def test_missing_features_are_refused(make_pipeline, eval_sizes, tmp_path):
    cfg, df, _, _ = make_pipeline(resolutions=[32], jpeg_qualities=["none"], **eval_sizes)
    with pytest.raises(FeatureError, match="not extracted"):
        run_eval(cfg, df, feature_sets=["dct"], log=lambda _: None)
    assert not (cfg.paths.results / "runs").exists()


def test_split_requires_every_split(eval_pipeline):
    _, df, _ = eval_pipeline
    with pytest.raises(EvalError, match="xtest"):
        Split.of(df.filter(pl.col("split") != "xtest"))


def test_cli_eval_run(eval_pipeline, monkeypatch):
    cfg, _, cfg_path = eval_pipeline
    monkeypatch.setattr(run_mod, "FEATURE_SETS", {"dct": ("dct",)})
    out = runner.invoke(app, ["-c", str(cfg_path), "eval", "run"])
    assert out.exit_code == 0, out.output
    assert "metrics.parquet" in out.output
    assert pl.read_parquet(cfg.paths.results / "metrics.parquet").height == 2 * 2 * 2 * 2


def test_git_state_ignores_untracked_outputs(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "new.parquet").write_bytes(b"x")
    state = run_mod.git_state(tmp_path)
    assert len(state["sha"]) == 40
    assert state["dirty"] is False
    (tmp_path / "tracked.txt").write_text("a", encoding="utf-8")
    git("add", "tracked.txt")
    assert run_mod.git_state(tmp_path)["dirty"] is True


def test_git_state_without_git(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no git")

    monkeypatch.setattr(run_mod.subprocess, "run", boom)
    assert run_mod.git_state(tmp_path) == {"sha": "unknown", "dirty": None}


def test_corrupt_cache_file_is_refitted(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    path = cache_path(eval_dir(cfg), cfg.conditions[0], "dct", "lr", 0)
    path.write_bytes(b"not an npz")
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    (s0,) = [line for line in lines if line.startswith(f"{cfg.conditions[0].id} dct lr s0")]
    assert not s0.endswith("(cached)")
    with np.load(path) as z:
        assert z["test"].shape == (len(Split.of(df).rows["test"]),)


def _lr_line(lines, cfg):
    (line,) = [x for x in lines if x.startswith(f"{cfg.conditions[0].id} dct lr s0")]
    return line


@pytest.mark.parametrize("change", ["label", "split", "version"])
def test_cache_is_bound_to_labels_split_and_code_version(
    eval_pipeline, tmp_path, monkeypatch, change
):
    cfg, df, _ = eval_pipeline
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    if change == "label":
        test_rows = Split.of(df).rows["test"]
        a, b = (int(i) for i in test_rows[[0, -1]])
        labels = df["label"].to_list()
        labels[a], labels[b] = labels[b], labels[a]
        df = df.with_columns(pl.Series("label", labels, dtype=df["label"].dtype))
    elif change == "split":
        split = Split.of(df)
        a, b = int(split.rows["test"][0]), int(split.rows["xtest"][0])
        s = df["split"].to_list()
        s[a], s[b] = s[b], s[a]
        df = df.with_columns(pl.Series("split", s, dtype=df["split"].dtype))
    else:
        monkeypatch.setattr(run_mod, "CACHE_VERSION", run_mod.CACHE_VERSION + 1)
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    assert not _lr_line(lines, cfg).endswith("(cached)")


def test_truncated_cache_file_is_refitted(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    path = cache_path(eval_dir(cfg), cfg.conditions[0], "dct", "lr", 0)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    assert not _lr_line(lines, cfg).endswith("(cached)")


def test_log_records_fit_commit_and_reused_lr(eval_pipeline, tmp_path, monkeypatch):
    cfg, df, _ = eval_pipeline
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "a" * 40, "dirty": False})
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "b" * 40, "dirty": False})
    _, run_dir = run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    entries = [json.loads(x) for x in (run_dir / "log.jsonl").read_text().splitlines()]
    assert {e["fit_sha"] for e in entries} == {"a" * 40}
    assert [e["reused"] for e in entries if e["condition"] == cfg.conditions[0].id] == [False, True]


def test_git_state_counts_untracked_source_as_dirty(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "new_module.py").write_text("x = 1\n", encoding="utf-8")
    assert run_mod.git_state(tmp_path / "src")["dirty"] is True


def test_fits_made_on_a_dirty_tree_are_never_reused(eval_pipeline, tmp_path, monkeypatch):
    cfg, df, _ = eval_pipeline
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "c" * 40, "dirty": True})
    _, run_dir = run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    entries = [json.loads(x) for x in (run_dir / "log.jsonl").read_text().splitlines()]
    assert {e["fit_dirty"] for e in entries} == {True}
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "c" * 40, "dirty": False})
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    assert not _lr_line(lines, cfg).endswith("(cached)")
    lines.clear()
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    assert _lr_line(lines, cfg).endswith("(cached)")


def test_fits_without_a_known_commit_are_never_reused(eval_pipeline, monkeypatch):
    cfg, df, _ = eval_pipeline
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "unknown", "dirty": None})
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lambda _: None)
    monkeypatch.setattr(run_mod, "git_state", lambda root=None: {"sha": "d" * 40, "dirty": False})
    lines: list[str] = []
    run_eval(cfg, df, feature_sets=["dct"], heads=["lr"], log=lines.append)
    assert not _lr_line(lines, cfg).endswith("(cached)")


def test_git_state_unknown_inside_an_ignored_folder(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    git("add", ".gitignore")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x")
    pkg = tmp_path / ".venv" / "site-packages" / "spectrum"
    pkg.mkdir(parents=True)
    assert run_mod.git_state(pkg) == {"sha": "unknown", "dirty": None}
    assert len(run_mod.git_state(tmp_path)["sha"]) == 40


def test_metrics_carry_class_rates_consistent_with_accuracy(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out, _ = run_eval(cfg, df, feature_sets=["dct"], log=lambda _: None)
    for r in out.iter_rows(named=True):
        y = Split.of(df).labels[Split.of(df).rows[r["eval_set"]]]
        pos = float(y.mean())
        assert 0 <= r["tpr"] <= 1
        assert 0 <= r["tnr"] <= 1
        assert r["acc"] == pytest.approx(pos * r["tpr"] + (1 - pos) * r["tnr"])
