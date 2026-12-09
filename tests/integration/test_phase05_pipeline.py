import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from spectrum.config import load_config
from spectrum.data.degrade import load_condition
from spectrum.data.manifest import read_manifest
from spectrum.features.dct import dct_features_batch
from spectrum.features.store import feature_path, feature_sidecar

SCRIPT = Path(sys.executable).parent / ("spectrum.exe" if sys.platform == "win32" else "spectrum")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def spectrum(cfg: Path, *args: str, cwd: Path, ok: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(SCRIPT), "-c", str(cfg), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if ok:
        assert proc.returncode == 0, proc.stderr
    proc.stdout = ANSI.sub("", proc.stdout)
    return proc


def test_dct_branch_end_to_end_through_the_console_script(raw_tree, make_config, tmp_path):
    cfg_path = make_config(raw_tree, resolutions=[32], jpeg_qualities=["none", 75])
    cfg = load_config(cfg_path)
    spectrum(cfg_path, "data", "build", "--workers", "2", cwd=tmp_path)
    spectrum(cfg_path, "data", "degrade", "--workers", "2", cwd=tmp_path)
    first = spectrum(cfg_path, "features", "dct", cwd=tmp_path)
    assert first.stdout.count(": written") == 2
    assert spectrum(cfg_path, "features", "validate", "dct", cwd=tmp_path).stdout.count(": ok") == 2
    figs = spectrum(cfg_path, "report", "dct", cwd=tmp_path).stdout.split()
    assert sorted(Path(p).name for p in figs) == [
        "dct_ac_r32.csv", "dct_ac_r32.png", "dct_radial_r32.csv", "dct_radial_r32.png",
    ]  # fmt: skip

    df = read_manifest(cfg.paths.processed / "manifest.parquet")
    images = cfg.paths.processed / "images"
    for cond in cfg.conditions:
        got = np.load(feature_path(cfg.paths.features, "dct", cond))
        ref = dct_features_batch(np.ascontiguousarray(load_condition(images, cond, df)))
        np.testing.assert_array_equal(got, ref)
        meta = json.loads(feature_sidecar(cfg.paths.features, "dct", cond).read_text())
        image_meta = json.loads((images / f"{cond.id}.json").read_text())
        assert meta["source_array_sha256"] == image_meta["array_sha256"]

    again = spectrum(cfg_path, "features", "dct", cwd=tmp_path)
    assert again.stdout.count(": present") == 2


def test_rebuilt_images_make_dct_features_stale(raw_tree, make_config, tmp_path):
    cfg_path = make_config(raw_tree, resolutions=[32], jpeg_qualities=["none"])
    spectrum(cfg_path, "data", "build", "--workers", "1", cwd=tmp_path)
    spectrum(cfg_path, "data", "degrade", "--workers", "1", cwd=tmp_path)
    spectrum(cfg_path, "features", "dct", cwd=tmp_path)
    cfg2 = make_config(raw_tree, resolutions=[32], jpeg_qualities=["none"], seed=3)
    spectrum(cfg2, "data", "build", "--force", "--workers", "1", cwd=tmp_path)
    spectrum(cfg2, "data", "degrade", "--force", "--workers", "1", cwd=tmp_path)
    bad = spectrum(cfg2, "features", "validate", "dct", cwd=tmp_path, ok=False)
    assert bad.returncode == 1
    assert "manifest" in bad.stdout
    refused = spectrum(cfg2, "features", "dct", cwd=tmp_path, ok=False)
    assert refused.returncode == 2
    assert "--force" in refused.stderr
    spectrum(cfg2, "features", "dct", "--force", cwd=tmp_path)
    assert spectrum(cfg2, "features", "validate", "dct", cwd=tmp_path).returncode == 0
