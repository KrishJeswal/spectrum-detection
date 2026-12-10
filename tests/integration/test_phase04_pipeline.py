import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from spectrum.config import load_config

SCRIPT = Path(sys.executable).parent / ("spectrum.exe" if sys.platform == "win32" else "spectrum")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
pytestmark = pytest.mark.slow


def spectrum(cfg: Path, *args: str, cwd: Path) -> str:
    proc = subprocess.run(
        [str(SCRIPT), "-c", str(cfg), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    return ANSI.sub("", proc.stdout)


def test_eval_end_to_end_with_real_weights(raw_tree, make_config, eval_sizes, tmp_path):
    cfg_path = make_config(raw_tree, resolutions=[32], jpeg_qualities=["none"], **eval_sizes)
    cfg = load_config(cfg_path)
    for args in (
        ("data", "build", "--workers", "2"),
        ("data", "degrade", "--workers", "2"),
        ("features", "dct"),
        ("features", "vit", "--model", "clip", "--device", "cpu", "--batch-size", "16"),
        ("features", "vit", "--model", "imagenet", "--device", "cpu", "--batch-size", "16"),
    ):
        spectrum(cfg_path, *args, cwd=tmp_path)
    out = spectrum(cfg_path, "eval", "run", cwd=tmp_path)
    assert "16 rows" in out
    metrics = pl.read_parquet(cfg.paths.results / "metrics.parquet")
    assert metrics.height == 1 * 4 * 2 * 1 * 2
    (run_dir,) = (cfg.paths.results / "runs").iterdir()
    assert {p.name for p in run_dir.iterdir()} == {
        "config.json",
        "git.json",
        "log.jsonl",
        "summary.json",
    }
    controls = spectrum(cfg_path, "eval", "controls", "--n-perm", "2", cwd=tmp_path)
    assert "r32_qnone: mean shuffle AUC" in controls
    spectrum(cfg_path, "eval", "deltas", cwd=tmp_path)
    deltas = pl.read_parquet(cfg.paths.results / "deltas.parquet")
    assert deltas.height == 1 * 2 * 2 * 3 * 1
    assert deltas.filter(pl.col("best_single")).height == 2 * 2
    out = spectrum(cfg_path, "report", "plots", cwd=tmp_path)
    figures = cfg.paths.results / "figures"
    for stem in ("auc_vs_resolution", "auc_heatmap", "cross_dataset_drop", "delta_forest"):
        assert (figures / f"{stem}.png").stat().st_size > 0
        assert str(figures / f"{stem}.csv") in out
    assert (figures / "claims.csv").exists()
    assert (figures / "dct_radial_r32.png").exists()
