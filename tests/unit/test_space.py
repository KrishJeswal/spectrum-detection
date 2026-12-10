import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.space import CPU_INDEX, SpaceError, assemble_space, requirements

ROOT = Path(__file__).resolve().parents[2]


def test_requirements_are_the_core_deps_plus_the_demo_group():
    reqs = requirements(ROOT / "pyproject.toml")
    assert "torch==2.15.0" in reqs
    assert "scikit-learn==1.9.1" in reqs
    assert any(r.startswith("gradio>=6.32.0") for r in reqs)
    assert not any(r.startswith(("pytest", "ruff", "pyright")) for r in reqs)


def test_space_is_self_contained(tmp_path):
    out = tmp_path / "space"
    files = assemble_space(ROOT, out)
    rel = {p.relative_to(out).as_posix() for p in files}
    assert {"app.py", "README.md", "requirements.txt"} <= rel
    assert "src/spectrum/demo.py" in rel
    assert "results/demo/fusion_scorer.json" in rel
    assert "results/figures/dct_radial_r64.csv" in rel
    assert not any("__pycache__" in r for r in rel)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in card
    assert "sdk_version: 6.32.0" in card
    lines = (out / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == CPU_INDEX


def test_space_app_imports_its_own_copy_of_the_package(tmp_path):
    pytest.importorskip("gradio")
    out = tmp_path / "space"
    assemble_space(ROOT, out)
    # A fresh interpreter, so `spectrum` must come from the Space's own src/.
    code = (
        "import runpy\n"
        f"ns = runpy.run_path({str(out / 'app.py')!r}, run_name='space')\n"
        "import spectrum\n"
        f"assert spectrum.__file__.startswith({str(out)!r}), spectrum.__file__\n"
        "assert type(ns['app']).__name__ == 'Blocks'\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr


def test_space_refuses_to_replace_the_project(tmp_path):
    with pytest.raises(SpaceError, match="contains the project"):
        assemble_space(ROOT, ROOT.parent)


def test_space_explains_missing_inputs(tmp_path):
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text())
    with pytest.raises(SpaceError, match="demo export"):
        assemble_space(tmp_path, tmp_path / "out")


def test_cli_demo_space(tmp_path):
    out = tmp_path / "space"
    result = CliRunner().invoke(app, ["demo", "space", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "app.py").exists()
    bad = CliRunner().invoke(app, ["demo", "space", "--out", str(ROOT)])
    assert bad.exit_code == 2
