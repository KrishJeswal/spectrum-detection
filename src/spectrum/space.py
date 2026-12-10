import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from spectrum.demo import RESOLUTIONS

# The lock resolves Linux torch/torchvision to their +cpu builds, which live on this index
# (PyPI stays the main index for everything else).
CPU_INDEX = "--extra-index-url https://download.pytorch.org/whl/cpu"
MARKER = ".spectrum-space"
APP = """import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from spectrum.demo import ClipEmbedder, build_app, launch  # noqa: E402

embedder = ClipEmbedder()
# Download the CLIP weights while the page loads, not inside the first visitor's request.
threading.Thread(target=embedder.warm, daemon=True).start()
app = build_app(ROOT / "results" / "figures", embedder=embedder)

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

The classifiers reach test AUC {test} on held-out faces from their training dataset but only
{xtest} on a different dataset, where most real faces were scored fake. A score on your own
photo means little.
"""


class SpaceError(Exception):
    pass


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~ ;\[]", requirement.strip(), maxsplit=1)[0].lower()


def requirements(root: Path) -> list[str]:
    """Pinned runtime requirements from uv.lock: the core dependencies plus the `demo` group
    (D-036, D-046), with platform markers, no dev tools and no hashes."""
    try:
        done = subprocess.run(
            ["uv", "export", "--frozen", "--no-dev", "--group", "demo", "--no-hashes",
             "--no-emit-project"],
            cwd=root, capture_output=True, text=True, check=True,
        )  # fmt: skip
    except FileNotFoundError:
        raise SpaceError("`uv` is needed to export the pinned requirements") from None
    except subprocess.CalledProcessError as e:
        raise SpaceError(f"uv export failed: {e.stderr.strip()}") from None
    return [
        line
        for line in done.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _gradio_version(root: Path) -> str:
    meta = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    spec = next(
        (
            d
            for d in meta["dependency-groups"]["demo"]
            if isinstance(d, str) and _name(d) == "gradio"
        ),
        None,
    )
    if spec is None:
        raise SpaceError("the demo dependency group has no gradio requirement")
    # ">=6.32.0,<6.33" -> "6.32.0", the version the lock resolves.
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


def _auc_range(scorer: Path, key: str) -> str:
    values = [e[key] for e in json.loads(scorer.read_text(encoding="utf-8"))["conditions"].values()]
    return f"{min(values):.2f}-{max(values):.2f}"


def _prepare_out(root: Path, out: Path) -> None:
    """Empty `out` for a rebuild, keeping `.git` (a cloned Space repo). Only folders this tool
    made (marked with MARKER) or empty ones are touched; inside the project only `dist/`."""
    if out == root or root.is_relative_to(out):
        raise SpaceError(f"refusing to write the Space to {out}: it contains the project")
    if out.is_relative_to(root) and not out.is_relative_to(root / "dist"):
        raise SpaceError(f"refusing to write the Space to {out}: inside the project use dist/")
    if out.exists() and not out.is_dir():
        raise SpaceError(f"{out} is a file")
    if out.exists():
        entries = [p for p in out.iterdir() if p.name != ".git"]
        if entries and not (out / MARKER).exists():
            raise SpaceError(
                f"refusing to replace {out}: it is not empty and wasn't made by `demo space`"
            )
        for p in entries:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)


def assemble_space(root: Path, out: Path) -> list[Path]:
    """Write a self-contained Hugging Face Space (Gradio SDK) to `out`."""
    root, out = root.resolve(), out.resolve()
    files = needed_files(root)
    reqs = requirements(root)
    gradio = _gradio_version(root)
    _prepare_out(root, out)
    (out / MARKER).write_text("written by `spectrum demo space`\n", encoding="utf-8")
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
    scorer = root / "results" / "demo" / "fusion_scorer.json"
    card = CARD.format(
        gradio=gradio, test=_auc_range(scorer, "test_auc"), xtest=_auc_range(scorer, "xtest_auc")
    )
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    return sorted(p for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
