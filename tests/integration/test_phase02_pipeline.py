import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PIL import Image

from spectrum.config import load_config
from spectrum.data.degrade import array_path, load_condition, sidecar_path
from spectrum.data.ingest import build_manifest
from spectrum.data.manifest import read_manifest, write_manifest
from spectrum.imageops import degrade

SCRIPT = Path(sys.executable).parent / ("spectrum.exe" if sys.platform == "win32" else "spectrum")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def spectrum(cfg: Path, *args: str, cwd: Path) -> str:
    proc = subprocess.run(
        [str(SCRIPT), "-c", str(cfg), "data", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    return ANSI.sub("", proc.stdout)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pipeline(raw_tree, make_config, tmp_path):
    cfg_path = make_config(raw_tree)
    cfg = load_config(cfg_path)
    build_out = spectrum(cfg_path, "build", "--workers", "2", cwd=tmp_path)
    degrade_out = spectrum(cfg_path, "degrade", "--workers", "2", cwd=tmp_path)
    return cfg, cfg_path, build_out, degrade_out


def test_build_then_degrade_meets_the_dct_contract(pipeline):
    cfg, _, build_out, degrade_out = pipeline
    assert "manifest written" in build_out
    assert degrade_out.count(": written") == len(cfg.conditions)

    df = read_manifest(cfg.paths.processed / "manifest.parquet")
    counts = {(s, y): n for s, y, n in df.group_by("split", "label").len().rows()}
    assert counts == {(s, y): 2 for s in ("train", "val", "test", "xtest") for y in (0, 1)}
    assert df["md5"].n_unique() == df.height
    assert df.group_by("group_id").agg(pl.col("split").n_unique())["split"].max() == 1

    images = cfg.paths.processed / "images"
    for cond in cfg.conditions:
        arr = load_condition(images, cond, df)
        assert arr.shape == (df.height, cond.resolution, cond.resolution, 3)
        for i, rel in enumerate(df["orig_path"]):
            with Image.open(cfg.paths.raw / rel) as im:
                assert np.array_equal(arr[i], degrade(im, cond)), (cond.id, rel)


def test_reruns_are_noops(pipeline, tmp_path):
    cfg, cfg_path, _, _ = pipeline
    images = cfg.paths.processed / "images"
    manifest = cfg.paths.processed / "manifest.parquet"
    before = {p.name: sha(p) for p in [manifest, *images.iterdir()]}
    assert "manifest unchanged" in spectrum(cfg_path, "build", "--workers", "2", cwd=tmp_path)
    again = spectrum(cfg_path, "degrade", "--workers", "2", cwd=tmp_path)
    assert again.count(": present") == len(cfg.conditions)
    assert {p.name: sha(p) for p in [manifest, *images.iterdir()]} == before


def test_parallel_cli_build_equals_in_process_build(pipeline, tmp_path):
    cfg, _, _, _ = pipeline
    df, _ = build_manifest(cfg.paths.raw, cfg.data, workers=1)
    local = tmp_path / "local.parquet"
    write_manifest(df, local)
    assert sha(local) == sha(cfg.paths.processed / "manifest.parquet")


def test_interrupted_condition_is_rebuilt_identically(pipeline, tmp_path):
    cfg, cfg_path, _, _ = pipeline
    images = cfg.paths.processed / "images"
    victim = cfg.conditions[-1]
    original = sha(array_path(images, victim))
    sidecar_path(images, victim).unlink()
    out = spectrum(cfg_path, "degrade", "--workers", "2", cwd=tmp_path)
    assert f"{victim.id}: written" in out
    assert out.count(": present") == len(cfg.conditions) - 1
    assert sha(array_path(images, victim)) == original
