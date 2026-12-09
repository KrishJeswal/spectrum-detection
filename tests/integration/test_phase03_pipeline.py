import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spectrum.config import load_config
from spectrum.data.degrade import load_condition
from spectrum.data.manifest import read_manifest
from spectrum.features.store import feature_path, feature_sidecar
from spectrum.features.vit import extract, load_model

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


@pytest.mark.parametrize("branch", ["clip", "imagenet"])
def test_real_vit_end_to_end_through_the_console_script(branch, raw_tree, make_config, tmp_path):
    cfg_path = make_config(raw_tree, resolutions=[32], jpeg_qualities=["none", 75])
    cfg = load_config(cfg_path)
    spectrum(cfg_path, "data", "build", "--workers", "2", cwd=tmp_path)
    spectrum(cfg_path, "data", "degrade", "--workers", "2", cwd=tmp_path)
    args = ("features", "vit", "--model", branch, "--device", "cpu", "--batch-size", "8")
    assert spectrum(cfg_path, *args, cwd=tmp_path).count(": written") == 2
    assert spectrum(cfg_path, "features", "validate", branch, cwd=tmp_path).count(": ok") == 2
    assert spectrum(cfg_path, *args, cwd=tmp_path).count(": present") == 2

    df = read_manifest(cfg.paths.processed / "manifest.parquet")
    images = cfg.paths.processed / "images"
    model, mean, std, info = load_model(branch, "cpu")
    for cond in cfg.conditions:
        got = np.load(feature_path(cfg.paths.features, branch, cond))
        ref = extract(model, load_condition(images, cond, df), mean, std, "cpu", batch_size=8)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
        meta = json.loads(
            feature_sidecar(cfg.paths.features, branch, cond).read_text(encoding="utf-8")
        )
        assert meta["extractor"]["model"] == info["model"]
        assert meta["dim"] == 768
