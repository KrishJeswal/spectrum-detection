import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.eval.controls import FEATURE_SET, LEAK_BOUND, run_controls, shuffled_labels, summarise
from spectrum.eval.run import Split, eval_dir

runner = CliRunner()


def test_shuffle_permutes_train_and_val_only(eval_pipeline):
    _, df, _ = eval_pipeline
    split = Split.of(df)
    y = shuffled_labels(split, seed=0, perm=3)
    for s in ("train", "val"):
        idx = split.rows[s]
        assert sorted(y[idx]) == sorted(split.labels[idx])
    assert (y[split.rows["train"]] != split.labels[split.rows["train"]]).any()
    for s in ("test", "xtest"):
        np.testing.assert_array_equal(y[split.rows[s]], split.labels[split.rows[s]])
    np.testing.assert_array_equal(y, shuffled_labels(split, 0, 3))
    assert not np.array_equal(y, shuffled_labels(split, 0, 4))


def per_fit(aucs: dict[str, list[float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"condition": c, "perm": k, "auc": a}
            for c, vals in aucs.items()
            for k, a in enumerate(vals)
        ]
    )


def test_summary_interval_and_pass_rules():
    rng = np.random.default_rng(0)
    clean = list(0.5 + rng.normal(0, 0.02, 10))
    leak = [0.7] * 10
    drift = list(0.56 + rng.normal(0, 0.002, 10))
    out = summarise(per_fit({"a": clean, "b": leak, "c": drift}), n_conditions=3)
    a, b, c = out.rows(named=True)
    assert a["pass"]
    assert a["level"] == pytest.approx(1 - 0.05 / 3)
    assert a["mean_auc"] == pytest.approx(np.mean(clean))
    assert a["lo"] < 0.5 < a["hi"]
    assert not b["pass"]
    assert not b["within_leak_bound"]
    assert c["within_leak_bound"]
    assert not c["covers_0_5"]
    assert not c["pass"]
    assert LEAK_BOUND == (0.40, 0.60)


def test_run_controls_writes_per_fit_summary_and_shortcut(eval_pipeline):
    cfg, df, _ = eval_pipeline
    fits, summary = run_controls(cfg, df, n_perm=3, log=lambda _: None)
    assert fits.height == len(cfg.conditions) * 3
    assert set(fits["feature_set"]) == {FEATURE_SET}
    assert summary.height == len(cfg.conditions)
    assert summary["level"].unique().item() == pytest.approx(1 - 0.05 / len(cfg.conditions))
    stored = pl.read_parquet(cfg.paths.results / "controls.parquet")
    assert stored.filter(pl.col("kind") == "label_shuffle").height == fits.height
    shortcut = stored.filter(pl.col("kind") == "shortcut_lap_mean")
    assert sorted(shortcut["eval_set"]) == ["test", "xtest"]
    assert pl.read_parquet(cfg.paths.results / "controls_summary.parquet").equals(summary)
    assert (eval_dir(cfg) / "controls").is_dir()
    assert not (eval_dir(cfg) / cfg.conditions[0].id).exists()


def test_rerun_is_cached_and_identical(eval_pipeline):
    cfg, df, _ = eval_pipeline
    first, _ = run_controls(cfg, df, n_perm=2, log=lambda _: None)
    lines: list[str] = []
    second, _ = run_controls(cfg, df, n_perm=2, log=lines.append)
    assert second.equals(first)
    fits = [line for line in lines if " shuffle " in line]
    assert fits
    assert all(line.endswith("(cached)") for line in fits)


def test_cli_eval_controls(eval_pipeline):
    _, _, cfg_path = eval_pipeline
    out = runner.invoke(app, ["-c", str(cfg_path), "eval", "controls", "--n-perm", "2"])
    assert out.exit_code == 0, out.output
    assert "controls_summary.parquet" in out.output
    assert (
        runner.invoke(app, ["-c", str(cfg_path), "eval", "controls", "--n-perm", "1"]).exit_code
        == 2
    )


def test_control_rows_carry_provenance_and_shortcut_metrics(eval_pipeline):
    cfg, df, _ = eval_pipeline
    fits, summary = run_controls(cfg, df, n_perm=2, log=lambda _: None)
    assert set(fits["fit_sha"].to_list()) == {"0" * 40}
    assert set(summary["fit_sha"].to_list()) == {"0" * 40}
    full = pl.read_parquet(cfg.paths.results / "controls.parquet")
    lap = full.filter(pl.col("kind") == "shortcut_lap_mean")
    for col in ("eer", "acc", "acc_lo", "acc_hi", "threshold"):
        assert lap[col].null_count() == 0
    assert lap["threshold"].n_unique() == 1


def test_feature_files_are_hashed_once_per_condition(eval_pipeline, monkeypatch):
    from spectrum.eval import run as run_mod

    cfg, df, _ = eval_pipeline
    calls: list[str] = []
    real = run_mod.file_sha256

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(run_mod, "file_sha256", counting)
    run_controls(cfg, df, n_perm=3, log=lambda _: None)
    assert len(calls) == 2 * len(cfg.conditions)
