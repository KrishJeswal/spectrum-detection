import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.space import CPU_INDEX, SpaceError, assemble_space, requirements

ROOT = Path(__file__).resolve().parents[2]


def test_requirements_are_pinned_from_the_lock_without_dev_tools():
    reqs = requirements(ROOT)
    names = {r.split("==")[0] for r in reqs}
    assert "torch==2.15.0+cpu ; sys_platform == 'linux'" in reqs
    assert "scikit-learn==1.9.1" in reqs
    assert "gradio==6.32.0" in reqs
    assert all("==" in r for r in reqs)
    assert not names & {"pytest", "ruff", "pyright"}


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
    assert "test AUC 0.86-0.97" in card
    assert "0.56-0.67 on a different dataset" in card
    # Hugging Face rejects the upload when short_description exceeds 60 characters.
    short = next(line for line in card.splitlines() if line.startswith("short_description:"))
    assert len(short.split(":", 1)[1].strip()) <= 60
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


@pytest.mark.parametrize("inside", ["src", ".dev", "results"])
def test_space_refuses_project_folders_outside_dist(inside):
    with pytest.raises(SpaceError, match="use dist/"):
        assemble_space(ROOT, ROOT / inside)


def test_space_refuses_a_folder_it_did_not_make(tmp_path):
    out = tmp_path / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    with pytest.raises(SpaceError, match="wasn't made by"):
        assemble_space(ROOT, out)
    assert (out / "notes.txt").read_text() == "keep me"


def test_rebuild_keeps_the_space_repo_git_folder(tmp_path):
    out = tmp_path / "space"
    (out / ".git").mkdir(parents=True)
    (out / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assemble_space(ROOT, out)
    (out / "stale.txt").write_text("old build")
    files = assemble_space(ROOT, out)
    assert (out / ".git" / "HEAD").exists()
    assert not (out / "stale.txt").exists()
    assert not any(".git" in f.parts for f in files)


def test_space_explains_missing_inputs(tmp_path):
    with pytest.raises(SpaceError, match="demo export"):
        assemble_space(tmp_path, tmp_path / "out")


def test_cli_demo_space(tmp_path):
    out = tmp_path / "space"
    result = CliRunner().invoke(app, ["demo", "space", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "app.py").exists()
    bad = CliRunner().invoke(app, ["demo", "space", "--out", str(ROOT)])
    assert bad.exit_code == 2
