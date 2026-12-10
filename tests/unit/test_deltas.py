import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.eval.deltas import SINGLES, claim, run_deltas
from spectrum.eval.metrics import auc
from spectrum.eval.run import Split, cache_path, eval_dir, run_eval

runner = CliRunner()


@pytest.mark.parametrize(
    ("los", "his", "verdict"),
    [
        ([0.01, 0.02, 0.001], [0.05, 0.06, 0.04], "fusion better"),
        ([-0.05, -0.04, -0.06], [-0.01, -0.001, -0.02], "fusion worse"),
        ([0.01, -0.001, 0.02], [0.05, 0.04, 0.06], "no claim"),
        ([-0.01, -0.02, -0.01], [0.01, 0.02, 0.01], "no claim"),
        ([0.0, 0.01, 0.01], [0.03, 0.03, 0.03], "no claim"),
    ],
)
def test_claim_needs_every_seed(los, his, verdict):
    assert claim(los, his) == verdict


def test_deltas_rows_best_single_and_values(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    out = run_deltas(cfg, df, log=lambda _: None)
    n_cond, n_seed = len(cfg.conditions), len(cfg.eval.seeds)
    assert out.height == n_cond * 2 * 2 * len(SINGLES) * n_seed
    assert pl.read_parquet(cfg.paths.results / "deltas.parquet").equals(out)
    best = out.filter(pl.col("best_single")).select("condition", "head", "baseline").unique()
    assert best.height == n_cond * 2
    for cond, head, base in best.iter_rows():
        vals = out.filter((pl.col("condition") == cond) & (pl.col("head") == head))
        by = dict(vals.select("baseline", "baseline_val_auc").unique().iter_rows())
        assert by[base] == max(by.values())
    split = Split.of(df)
    cond = cfg.conditions[0]
    row = out.filter(
        (pl.col("condition") == cond.id)
        & (pl.col("head") == "mlp")
        & (pl.col("eval_set") == "test")
        & (pl.col("baseline") == "clip")
        & (pl.col("seed") == 1)
    )

    def scores(fs):
        with np.load(cache_path(eval_dir(cfg), cond, fs, "mlp", 1)) as z:
            return z["test"]

    y = split.labels[split.rows["test"]]
    assert row["delta"].item() == pytest.approx(auc(y, scores("dct+clip")) - auc(y, scores("clip")))
    assert (out["lo"] <= out["hi"]).all()
    assert (
        out.group_by("condition", "head", "eval_set", "baseline")
        .agg(pl.col("claim").n_unique())["claim"]
        .max()
        == 1
    )


def test_cli_eval_deltas(eval_pipeline, tmp_path):
    cfg, df, cfg_path = eval_pipeline
    run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    out = runner.invoke(app, ["-c", str(cfg_path), "eval", "deltas"])
    assert out.exit_code == 0, out.output
    assert "deltas.parquet" in out.output


def test_delta_rows_carry_both_fits_commits(eval_pipeline, tmp_path):
    cfg, df, _ = eval_pipeline
    out = run_deltas(cfg, df, log=lambda _: None)
    assert set(out["fit_sha"].to_list()) == {"0" * 40}
    assert set(out["baseline_fit_sha"].to_list()) == {"0" * 40}
