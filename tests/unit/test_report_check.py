import polars as pl
from test_viz_results import synthetic_deltas, synthetic_metrics
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.report_check import check_report

runner = CliRunner()


def controls_frames():
    per_fit = pl.DataFrame(
        {
            "kind": ["label_shuffle"] * 2 + ["shortcut_lap_mean"],
            "condition": ["r32_qnone", "r32_qnone", None],
            "eval_set": ["test", "test", "test"],
            "auc": [0.4812, 0.5234, 0.527],
            "auc_lo": [0.47, 0.51, 0.515],
            "auc_hi": [0.49, 0.53, 0.538],
        }
    )
    summary = pl.DataFrame(
        {
            "condition": ["r32_qnone"],
            "mean_auc": [0.5023],
            "sd_auc": [0.0297],
            "lo": [0.4111],
            "hi": [0.5935],
            "min_auc": [0.4812],
            "max_auc": [0.5234],
            "pass": [True],
        }
    )
    return per_fit, summary


def write_results(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    synthetic_metrics().write_parquet(results / "metrics.parquet")
    synthetic_deltas().write_parquet(results / "deltas.parquet")
    per_fit, summary = controls_frames()
    per_fit.write_parquet(results / "controls.parquet")
    summary.write_parquet(results / "controls_summary.parquet")
    return results


def report(table_cell: str = "0.904 / 0.904", prose: str = "CLIP reaches 0.904 at 32 px.") -> str:
    return f"""# Title

## 5. Earlier
Numbers here are not checked: 190,335 images, 0.123.

## 6. Evaluation

**Test AUC** (mean of 3 seeds; LR / MLP):

| condition | dct | imagenet | clip | dct+clip |
|---|---|---|---|---|
| r32_qnone | 0.704 / 0.704 | 0.804 / 0.804 | {table_cell} | 0.914 / 0.914 |

{prose} The control mean is 0.5023 and the rule level is 1 \u2212 0.05/12 with bound [0.40, 0.60].

| head | eval set | fusion better | no claim | fusion worse |
|---|---|---|---|---|
| LR | test | 12 | 0 | 0 |
| MLP | test | 0 | 12 | 0 |

## 7. Limitations
- A delta of 0.002 at most.

## 8. Reproduction
"""


def test_a_traceable_report_passes(tmp_path):
    results = write_results(tmp_path)
    assert check_report(report(), results) == []


def test_numbers_outside_sections_6_and_7_are_ignored(tmp_path):
    results = write_results(tmp_path)
    text = report().replace("0.123", "0.987")
    assert check_report(text, results) == []


def test_an_untraceable_prose_number_is_flagged(tmp_path):
    results = write_results(tmp_path)
    problems = check_report(report(prose="CLIP reaches 0.913 at 32 px."), results)
    assert len(problems) == 1
    assert "0.913" in problems[0]


def test_a_wrong_auc_table_cell_is_flagged_even_if_the_number_exists_elsewhere(tmp_path):
    results = write_results(tmp_path)
    problems = check_report(report(table_cell="0.904 / 0.804"), results)
    assert any("r32_qnone" in p and "clip" in p and "mlp" in p for p in problems)


def test_wrong_claim_counts_are_flagged(tmp_path):
    results = write_results(tmp_path)
    text = report().replace("| LR | test | 12 | 0 | 0 |", "| LR | test | 11 | 1 | 0 |")
    problems = check_report(text, results)
    assert any("LR" in p and "test" in p for p in problems)


def test_negative_numbers_use_the_unicode_minus(tmp_path):
    results = write_results(tmp_path)
    assert check_report(report(prose="The MLP delta is \u22120.001."), results) == []
    assert check_report(report(prose="The MLP delta is \u22120.007."), results) != []


def test_cli_report_check(tmp_path, make_config, raw_tree):
    cfg_path = make_config(raw_tree)
    from spectrum.config import load_config

    cfg = load_config(cfg_path)
    cfg.paths.results.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "source"
    src.mkdir()
    for f in write_results(src).iterdir():
        (cfg.paths.results / f.name).write_bytes(f.read_bytes())
    good = tmp_path / "good.md"
    good.write_text(report(), encoding="utf-8")
    bad = tmp_path / "bad.md"
    bad.write_text(report(prose="CLIP reaches 0.913."), encoding="utf-8")
    ok = runner.invoke(app, ["-c", str(cfg_path), "report", "check", "--report", str(good)])
    assert ok.exit_code == 0, ok.output
    fail = runner.invoke(app, ["-c", str(cfg_path), "report", "check", "--report", str(bad)])
    assert fail.exit_code == 1
    assert "0.913" in fail.output
    missing = runner.invoke(
        app, ["-c", str(cfg_path), "report", "check", "--report", str(tmp_path / "nope.md")]
    )
    assert missing.exit_code == 2
