import shutil
import tomllib
from pathlib import Path

from spectrum.demo import RESOLUTIONS

# Hugging Face installs requirements with pip; the CPU index keeps torch from pulling CUDA wheels
# (PyPI stays the fallback, so a version missing there still resolves).
CPU_INDEX = "--extra-index-url https://download.pytorch.org/whl/cpu"
APP = """import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from spectrum.demo import build_app, launch  # noqa: E402

app = build_app(ROOT / "results" / "figures")

if __name__ == "__main__":
    launch(app)
"""
CARD = """---
title: Spectrum Detection
emoji: 🔍
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Low-resolution deepfake face detection with DCT and ViT features
---

Low-resolution deepfake face detection using multi-scale DCT and Vision Transformers.
Upload a face crop, pick a resolution and JPEG quality, and see the degraded face, its DCT
spectrum and the fake probability from the evaluated DCT + CLIP classifier for that setting.

The classifiers reach test AUC 0.86-0.97 on held-out faces from their training dataset but only
0.56-0.67 on a different dataset, where most real faces were scored fake. Treat a score on your
own photo with caution.
"""


class SpaceError(Exception):
    pass


def requirements(pyproject: Path) -> list[str]:
    """Runtime requirements: the core dependencies plus the `demo` group (D-036)."""
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = list(meta["project"]["dependencies"])
    deps += [d for d in meta["dependency-groups"]["demo"] if isinstance(d, str)]
    return deps


def _gradio_version(reqs: list[str]) -> str:
    spec = next((r for r in reqs if r.startswith("gradio")), None)
    if spec is None:
        raise SpaceError("the demo dependency group has no gradio requirement")
    # ">=6.32.0,<6.33" -> "6.32.0": the Space runs the lowest version the pin allows.
    lower = next(
        (p[2:] for p in spec[len("gradio") :].split(",") if p.startswith((">=", "=="))), None
    )
    if lower is None:
        raise SpaceError(f"can't read a gradio version from {spec!r}")
    return lower


def needed_files(root: Path) -> list[Path]:
    figures = root / "results" / "figures"
    files = [figures / f"dct_{kind}_r{r}.csv" for r in RESOLUTIONS for kind in ("radial", "ac")]
    files.append(root / "results" / "demo" / "fusion_scorer.json")
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SpaceError(
            f"missing {', '.join(str(m) for m in missing)}; run `spectrum report dct` "
            "and `spectrum demo export` first"
        )
    return files


def assemble_space(root: Path, out: Path) -> list[Path]:
    """Write a self-contained Hugging Face Space (Gradio SDK) to `out`, replacing it."""
    root, out = root.resolve(), out.resolve()
    if out == root or root.is_relative_to(out):
        raise SpaceError(f"refusing to replace {out}: it contains the project")
    files = needed_files(root)
    reqs = requirements(root / "pyproject.toml")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(
        root / "src" / "spectrum",
        out / "src" / "spectrum",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for f in files:
        dest = out / f.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    (out / "app.py").write_text(APP, encoding="utf-8", newline="\n")
    (out / "requirements.txt").write_text(
        "\n".join([CPU_INDEX, *reqs]) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "README.md").write_text(
        CARD.format(gradio=_gradio_version(reqs)), encoding="utf-8", newline="\n"
    )
    return sorted(p for p in out.rglob("*") if p.is_file())
