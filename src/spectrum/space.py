import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

from spectrum.demo import RESOLUTIONS

MARKER = ".spectrum-space"
# Free Gradio Spaces run on ZeroGPU, which only accepts some torch versions (2.13.0 is the newest
# it allows). These replace the lock's torch/torchvision pins in the Space only; the project
# itself stays on the lock (D-047).
ZEROGPU_PINS = ("torch==2.13.0", "torchvision==0.28.0")
# The Space builder installs requirements.txt in one pip call with its own pins
# (`spaces==<its version>`, `gradio[oauth,mcp]==<sdk_version>`, ...). `spaces` is the builder's,
# and gradio's `mcp` extra caps pydantic below the lock's version, so the Space leaves these
# unpinned. Every other dependency is the lock's.
BUILDER_OWNED = ("spaces", "pydantic", "pydantic-core")
APP = """import sys
import threading
from pathlib import Path

# `spaces` must be imported before torch so it can patch CUDA on ZeroGPU.
try:
    import spaces
except ModuleNotFoundError:
    spaces = None

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from spectrum.demo import ClipEmbedder, build_app, launch  # noqa: E402

ON_ZEROGPU = spaces is not None and spaces.config.Config.zero_gpu
# Full float32 on the GPU (no TF32), so CLIP features stay as close as possible to the
# evaluated CPU/MPS ones.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

clip = ClipEmbedder(device="cuda" if ON_ZEROGPU else "cpu")


def embed(degraded):
    return clip(degraded)


if ON_ZEROGPU:
    # ZeroGPU wants the model on "cuda" at startup and attaches a GPU only inside GPU calls.
    clip.warm()
    embed = spaces.GPU(duration=30)(embed)
else:
    # Download the CLIP weights while the page loads, not inside the first visitor's request.
    threading.Thread(target=clip.warm, daemon=True).start()

app = build_app(ROOT / "results" / "figures", embedder=embed)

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
header: mini
short_description: Low-res deepfake face detection with DCT and ViT features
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


def space_requirements(locked: list[str]) -> list[str]:
    """The lock's pins with torch/torchvision swapped for ZEROGPU_PINS (D-047) and the
    BUILDER_OWNED packages left to the Space builder."""
    swapped = {_name(pin) for pin in ZEROGPU_PINS} | set(BUILDER_OWNED)
    return [r for r in locked if _name(r) not in swapped] + list(ZEROGPU_PINS)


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
    """Write a self-contained Hugging Face Space (Gradio SDK, ZeroGPU hardware) to `out`."""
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
        "\n".join(space_requirements(reqs)) + "\n", encoding="utf-8", newline="\n"
    )
    scorer = root / "results" / "demo" / "fusion_scorer.json"
    card = CARD.format(
        gradio=gradio, test=_auc_range(scorer, "test_auc"), xtest=_auc_range(scorer, "xtest_auc")
    )
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    return sorted(p for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
