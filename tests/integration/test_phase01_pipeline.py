import io
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrum.config import load_config
from spectrum.imageops import degrade, to_vit_input

ROOT = Path(__file__).parents[2]
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SCRIPT = Path(sys.executable).parent / ("spectrum.exe" if sys.platform == "win32" else "spectrum")


@pytest.fixture
def source_jpeg_file(tmp_path) -> Path:
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=75, subsampling=2)
    path = tmp_path / "face.jpg"
    path.write_bytes(buf.getvalue())
    return path


@pytest.mark.parametrize("forced_terminal", [False, True])
def test_installed_console_script_lists_groups(forced_terminal):
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
    if forced_terminal:
        env["GITHUB_ACTIONS"] = "true"  # makes Typer force rich styling, as on CI
    out = subprocess.run(
        [str(SCRIPT), "--help"], cwd=ROOT, env=env, capture_output=True, text=True, check=True
    ).stdout
    out = ANSI.sub("", out)
    for group in ("data", "features", "eval", "report", "demo"):
        assert re.search(rf"^\W*{group}\s", out, re.MULTILINE), group


def test_installed_console_script_rejects_bad_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("paths: {}\n")
    proc = subprocess.run(
        [str(SCRIPT), "--config", str(bad), "data"], cwd=ROOT, capture_output=True, text=True
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr


def test_every_configured_condition_from_a_jpeg_file(source_jpeg_file):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    with Image.open(source_jpeg_file) as img:
        for cond in cfg.conditions:
            small = degrade(img, cond)
            assert small.shape == (cond.resolution, cond.resolution, 3)
            vit = to_vit_input(small)
            assert vit.shape == (224, 224, 3)
            assert vit.dtype == np.uint8
