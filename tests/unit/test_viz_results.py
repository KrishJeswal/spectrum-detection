import csv
import itertools

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.eval.deltas import run_deltas
from spectrum.eval.run import run_eval
from spectrum.viz.results import (
    FIGURES,
    SERIES_ORDER,
    ResultsError,
    load_results,
    results_figures,
    summarise_metrics,
)

runner = CliRunner()
CONDS = [(r, q) for r in (32, 64, 128) for q in (None, 90, 75, 50)]


def _cond_id(r, q):
    return f"r{r}_q{'none' if q is None else q}"


def synthetic_metrics() -> pl.DataFrame:
    rows = []
    fs_base = {"dct": 0.7, "imagenet": 0.8, "clip": 0.9, "dct+clip": 0.91}
    for (r, q), fs, head, seed, es in itertools.product(
        CONDS, fs_base, ("lr", "mlp"), (0, 1, 2), ("test", "xtest")
    ):
        auc = fs_base[fs] + r / 10_000 + seed / 1000 - (0.2 if es == "xtest" else 0)
        rows.append(
            {
                "condition": _cond_id(r, q),
                "resolution": r,
                "jpeg_quality": q,
                "feature_set": fs,
                "head": head,
                "seed": seed,
                "eval_set": es,
                "auc": auc,
                "auc_lo": auc - 0.01,
                "auc_hi": auc + 0.01,
            }
        )
    return pl.DataFrame(rows, schema_overrides={"jpeg_quality": pl.Int64})


def synthetic_deltas() -> pl.DataFrame:
    rows = []
    for (r, q), head, es, seed in itertools.product(
        CONDS, ("lr", "mlp"), ("test", "xtest"), (0, 1, 2)
    ):
        for baseline in ("dct", "imagenet", "clip"):
            d = 0.002 if head == "lr" else -0.001
            rows.append(
                {
                    "condition": _cond_id(r, q),
                    "resolution": r,
                    "jpeg_quality": q,
                    "head": head,
                    "eval_set": es,
                    "baseline": baseline,
                    "best_single": baseline == "clip",
                    "seed": seed,
                    "delta": d,
                    "lo": d - 0.001,
                    "hi": d + 0.001,
                    "claim": "fusion better" if head == "lr" else "no claim",
                    "p_le_0": 0.0 if head == "lr" else 0.5,
                }
            )
    return pl.DataFrame(rows, schema_overrides={"jpeg_quality": pl.Int64})


def write_results(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    synthetic_metrics().write_parquet(results / "metrics.parquet")
    synthetic_deltas().write_parquet(results / "deltas.parquet")
    return results


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_summary_averages_seeds_and_orders_conditions():
    s = summarise_metrics(synthetic_metrics())
    assert s.height == 12 * 4 * 2 * 2
    row = s.filter(
        (pl.col("condition") == "r64_q75")
        & (pl.col("feature_set") == "clip")
        & (pl.col("head") == "lr")
        & (pl.col("eval_set") == "test")
    ).row(0, named=True)
    assert row["auc"] == pytest.approx(0.9 + 64 / 10_000 + 0.001)
    assert row["auc_sd"] == pytest.approx(0.001)
    assert row["n_seeds"] == 3
    assert row["auc_lo"] == pytest.approx(row["auc"] - 0.01)
    first = s.unique("condition", maintain_order=True)["condition"].to_list()
    assert first == [_cond_id(r, q) for r, q in CONDS]


def test_series_order_covers_every_feature_set():
    assert sorted(SERIES_ORDER) == sorted(["dct", "imagenet", "clip", "dct+clip"])


def test_every_figure_has_a_png_and_a_csv(tmp_path):
    results = write_results(tmp_path)
    out = tmp_path / "figures"
    written = results_figures(*load_results(results), out)
    names = {p.name for p in written}
    assert names == {f"{stem}.{ext}" for stem in FIGURES for ext in ("png", "csv")} | {"claims.csv"}
    for p in written:
        assert p.stat().st_size > 0


def test_csv_values_trace_to_the_parquet(tmp_path):
    results = write_results(tmp_path)
    out = tmp_path / "figures"
    metrics, deltas = load_results(results)
    results_figures(metrics, deltas, out)
    summary = summarise_metrics(metrics)
    rows = read_csv(out / "auc_vs_resolution.csv")
    assert len(rows) == summary.height
    pick = next(
        r
        for r in rows
        if (r["condition"], r["feature_set"], r["head"], r["eval_set"])
        == ("r128_q50", "dct", "mlp", "xtest")
    )
    want = summary.filter(
        (pl.col("condition") == "r128_q50")
        & (pl.col("feature_set") == "dct")
        & (pl.col("head") == "mlp")
        & (pl.col("eval_set") == "xtest")
    )["auc"][0]
    assert float(pick["auc"]) == pytest.approx(want, abs=1e-6)


def test_forest_keeps_every_seed_and_only_best_single_rows(tmp_path):
    results = write_results(tmp_path)
    out = tmp_path / "figures"
    results_figures(*load_results(results), out)
    rows = read_csv(out / "delta_forest.csv")
    assert len(rows) == 12 * 2 * 2 * 3
    assert {r["baseline"] for r in rows} == {"clip"}
    assert {r["claim"] for r in rows if r["head"] == "lr"} == {"fusion better"}


def test_cross_dataset_csv_has_the_drop(tmp_path):
    results = write_results(tmp_path)
    out = tmp_path / "figures"
    results_figures(*load_results(results), out)
    rows = read_csv(out / "cross_dataset_drop.csv")
    assert len(rows) == 12 * 4 * 2
    for r in rows:
        assert float(r["drop"]) == pytest.approx(float(r["test_auc"]) - float(r["xtest_auc"]))
        assert float(r["drop"]) == pytest.approx(0.2)


def test_missing_results_are_reported(tmp_path):
    with pytest.raises(ResultsError, match="spectrum eval run"):
        load_results(tmp_path)
    synthetic_metrics().write_parquet(tmp_path / "metrics.parquet")
    with pytest.raises(ResultsError, match="spectrum eval deltas"):
        load_results(tmp_path)


def test_incomplete_metrics_are_refused(tmp_path):
    results = write_results(tmp_path)
    m = synthetic_metrics().filter(pl.col("feature_set") != "imagenet")
    m.write_parquet(results / "metrics.parquet")
    with pytest.raises(ResultsError, match="imagenet"):
        results_figures(*load_results(results), tmp_path / "figures")


def test_rerun_overwrites_identically(tmp_path):
    results = write_results(tmp_path)
    out = tmp_path / "figures"
    results_figures(*load_results(results), out)
    first = {p.name: p.read_bytes() for p in out.glob("*.csv")}
    results_figures(*load_results(results), out)
    assert {p.name: p.read_bytes() for p in out.glob("*.csv")} == first


def test_cli_report_plots_writes_results_and_dct_figures(eval_pipeline, tmp_path):
    cfg, df, cfg_path = eval_pipeline
    run_eval(cfg, df, repo_root=tmp_path, log=lambda _: None)
    run_deltas(cfg, df, log=lambda _: None)
    result = runner.invoke(app, ["-c", str(cfg_path), "report", "plots"])
    assert result.exit_code == 0, result.output
    names = {p.name for p in (cfg.paths.results / "figures").iterdir()}
    assert {f"{s}.png" for s in FIGURES} <= names
    assert {"dct_radial_r32.png", "dct_ac_r32.png"} <= names


def test_cli_report_plots_without_results(make_pipeline):
    _, _, _, cfg_path = make_pipeline(resolutions=[32], jpeg_qualities=["none"])
    result = runner.invoke(app, ["-c", str(cfg_path), "report", "plots"])
    assert result.exit_code == 2
    assert "spectrum eval run" in result.output


def test_nan_auc_rows_do_not_break_the_heatmap(tmp_path):
    results = write_results(tmp_path)
    m = synthetic_metrics().with_columns(
        pl.when((pl.col("condition") == "r32_q50") & (pl.col("seed") == 0))
        .then(np.nan)
        .otherwise(pl.col("auc"))
        .alias("auc")
    )
    m.write_parquet(results / "metrics.parquet")
    written = results_figures(*load_results(results), tmp_path / "figures")
    assert written


def test_holm_steps_down_and_stops_at_the_first_failure():
    from spectrum.viz.results import holm

    assert holm([0.01, 0.04, 0.03, 0.005], alpha=0.05).tolist() == [True, False, False, True]
    assert holm([0.001, 0.001], alpha=0.05).tolist() == [True, True]
    assert holm([0.2, 0.3]).tolist() == [False, False]


def test_claims_table_intersection_union_p_values():
    from spectrum.viz.results import claims_table

    d = synthetic_deltas().with_columns(pl.lit(0.0).alias("p_le_0"))
    d = d.with_columns(
        pl.when(pl.col("head") == "mlp").then(0.5).otherwise(pl.col("p_le_0")).alias("p_le_0")
    )
    t = claims_table(d, n_boot=1000)
    assert t.height == 12 * 2 * 2
    lr = t.filter(pl.col("head") == "lr").row(0, named=True)
    assert lr["p_better"] == pytest.approx(1 / 1001)
    assert lr["p_two_sided"] == pytest.approx(2 / 1001)
    assert lr["holm_two_sided"] is False  # 2/1001 > 0.05/48: the bootstrap floor
    assert lr["holm_better"] is True
    mlp = t.filter(pl.col("head") == "mlp").row(0, named=True)
    assert mlp["holm_better"] is False
    assert lr["claim"] == "fusion better"
    assert lr["delta_mean"] == pytest.approx(0.002)


def test_claims_table_takes_the_least_favourable_seed_and_flags_worse():
    from spectrum.viz.results import claims_table

    d = synthetic_deltas()
    per_seed = {0: 0.0, 1: 0.002, 2: 0.01}
    d = d.with_columns(
        pl.when(pl.col("head") == "lr")
        .then(pl.col("seed").replace_strict(per_seed, return_dtype=pl.Float64))
        .otherwise(1.0)
        .alias("p_le_0")
    )
    t = claims_table(d, n_boot=1000)
    lr = t.filter(pl.col("head") == "lr").row(0, named=True)
    assert lr["p_better"] == pytest.approx(11 / 1001)
    assert lr["p_worse"] == pytest.approx(1.0)
    assert lr["p_two_sided"] == pytest.approx(22 / 1001)
    mlp = t.filter(pl.col("head") == "mlp").row(0, named=True)
    assert mlp["p_worse"] == pytest.approx(1 / 1001)
    assert mlp["p_two_sided"] == pytest.approx(2 / 1001)
    assert mlp["holm_worse"] is True
    assert lr["holm_worse"] is False
