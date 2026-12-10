import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrum.data.ingest import PRIMARY_TRAIN, X140K_TEST

FIXTURE_SIZE = 32
N_PER_FOLDER = 40


def _image_bytes(key: str, size: int) -> bytes:
    # Pixel values derived from sha256 so the fixture is RNG-free and stable everywhere.
    stream = b""
    counter = 0
    while len(stream) < size * size * 3:
        stream += hashlib.sha256(f"{key}:{counter}".encode()).digest()
        counter += 1
    img = Image.frombytes("RGB", (size, size), stream[: size * size * 3])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_raw_tree(raw: Path, size: int = FIXTURE_SIZE, n: int = N_PER_FOLDER) -> Path:
    for folders, stem in ((PRIMARY_TRAIN, "{cls}_{i}"), (X140K_TEST, "{i:05d}")):
        for rel, label in folders.items():
            cls = ("real", "fake")[label]
            d = raw / rel
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                name = stem.format(cls=cls, i=i) + ".jpg"
                (d / name).write_bytes(_image_bytes(f"{rel}/{i}", size))
    real = raw / "manjilkarki/Dataset/Train/Real"
    (real / "real_dup.jpg").write_bytes((real / "real_0.jpg").read_bytes())
    _near_duplicate_cluster(raw, size)
    return raw


NEAR_CLUSTER = [
    f"manjilkarki/Dataset/Train/{cls.title()}/{cls}_near{k}.jpg"
    for k, cls in enumerate(["real"] * 5 + ["fake"] * 5)
]


def _near_duplicate_cluster(raw: Path, size: int) -> None:
    # One scene saved ten times with a different single-pixel edit: distinct md5s,
    # pHash within 2 bits, mixed labels. It must form one group and land in one split.
    # The scene is built from all 64 low-frequency DCT cosines with distinct amplitudes, so
    # no pHash coefficient sits near the median (flat or blocky scenes flip bits on edits).
    amp = np.frombuffer(hashlib.sha256(b"near").digest() * 2, dtype=np.uint8)[:64]
    amp = (amp.astype(np.float64) - 127.5).reshape(8, 8)
    n = np.arange(size)
    basis = np.cos(np.pi * (2 * n[:, None] + 1) * np.arange(8)[None, :] / (2 * size))
    g = basis @ amp @ basis.T
    g = (g - g.min()) / (g.max() - g.min()) * 200 + 28
    base = np.repeat(g[..., None], 3, axis=-1).round().astype(np.int16)
    for k, rel in enumerate(NEAR_CLUSTER):
        arr = base.copy()
        arr[k, k] = np.clip(arr[k, k] + 60, 0, 255)
        Image.fromarray(arr.astype(np.uint8)).save(raw / rel, format="JPEG", quality=90)


def write_config(tmp: Path, raw: Path, **data_overrides: object) -> Path:
    data = {
        "seed": 0,
        "source_size": FIXTURE_SIZE,
        "n_train": 4,
        "n_val": 4,
        "n_test": 4,
        "n_xtest": 4,
        "phash_max_distance": 4,
        "resolutions": [8, 16],
        "jpeg_qualities": ["none", 75],
    }
    data.update(data_overrides)
    lines = [
        "paths:",
        f"  raw: '{raw.as_posix()}'",
        f"  processed: '{(tmp / 'processed').as_posix()}'",
        f"  features: '{(tmp / 'features').as_posix()}'",
        f"  results: '{(tmp / 'results').as_posix()}'",
        "data:",
        *(f"  {k}: {v}" for k, v in data.items()),
        "eval:",
        "  seeds: [0]",
        "  lr_C: [1]",
        "  mlp_hidden: [8]",
        "  mlp_alpha: [0.01]",
        "  n_bootstrap: 10",
        "  ci_level: 0.95",
    ]
    cfg = tmp / "cfg.yaml"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


@pytest.fixture
def raw_tree(tmp_path: Path) -> Path:
    return make_raw_tree(tmp_path / "raw")


@pytest.fixture
def make_config(tmp_path: Path):
    def make(raw: Path, **data_overrides: object) -> Path:
        return write_config(tmp_path, raw, **data_overrides)

    return make


@pytest.fixture
def near_cluster() -> list[str]:
    return list(NEAR_CLUSTER)


@pytest.fixture
def make_pipeline(raw_tree, make_config):
    def make(**data_overrides: object):
        from spectrum.config import load_config
        from spectrum.data.degrade import degrade_all
        from spectrum.data.ingest import build_manifest
        from spectrum.data.manifest import write_manifest

        cfg_path = make_config(raw_tree, **data_overrides)
        cfg = load_config(cfg_path)
        df, _ = build_manifest(cfg.paths.raw, cfg.data, workers=1)
        write_manifest(df, cfg.paths.processed / "manifest.parquet")
        images = cfg.paths.processed / "images"
        degrade_all(cfg.paths.raw, df, cfg.conditions, images, workers=1)
        return cfg, df, images, cfg_path

    return make


@pytest.fixture
def pipeline_outputs(make_pipeline):
    cfg, df, images, _ = make_pipeline()
    return cfg, df, images


EVAL_SIZES = {"n_train": 28, "n_val": 12, "n_test": 16, "n_xtest": 20}


def _standin_vit(branch: str, device: str):
    import timm
    import torch

    from spectrum.features.registry import VIT_MODELS
    from spectrum.features.vit import normalisation

    torch.manual_seed(0 if branch == "clip" else 1)
    model = timm.create_model(
        "vit_tiny_patch16_224", pretrained=False, depth=1, embed_dim=768, num_heads=12
    ).eval()
    mean, std = normalisation(model)
    return model, mean, std, {"model": VIT_MODELS[branch], "device": device}


@pytest.fixture
def eval_sizes() -> dict[str, int]:
    return dict(EVAL_SIZES)


@pytest.fixture
def eval_pipeline(make_pipeline):
    # 32 px x {none, 75}, enough rows per split for MLP early stopping; ViT features from a
    # seeded stand-in that reports the real model ids (so identity checks pass).
    from spectrum.config import load_config
    from spectrum.features.extract import extract_dct, extract_vit

    cfg, df, images, cfg_path = make_pipeline(
        resolutions=[32], jpeg_qualities=["none", 75], **EVAL_SIZES
    )
    text = cfg_path.read_text(encoding="utf-8")
    text = text.replace("seeds: [0]", "seeds: [0, 1]").replace("lr_C: [1]", "lr_C: [0.01, 1]")
    cfg_path.write_text(text, encoding="utf-8")
    cfg = load_config(cfg_path)
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    for branch in ("clip", "imagenet"):
        extract_vit(
            cfg.paths.features, images, df, branch, cfg.conditions, "cpu", 16, loader=_standin_vit
        )
    return cfg, df, cfg_path


@pytest.fixture(autouse=True)
def _hermetic_git_state(monkeypatch):
    # Without an explicit repo root, runs would read this checkout's state: a dirty working tree
    # would make every cached fit untrusted and the caching tests environment-dependent.
    from spectrum.eval import controls, deltas
    from spectrum.eval import run as run_mod

    real = run_mod.git_state

    def fake(root=None):
        return real(root) if root is not None else {"sha": "0" * 40, "dirty": False}

    for mod in (run_mod, controls, deltas):
        monkeypatch.setattr(mod, "git_state", fake)
