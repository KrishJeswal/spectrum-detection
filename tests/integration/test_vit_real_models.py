import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from spectrum.config import load_config
from spectrum.data.degrade import load_condition
from spectrum.data.manifest import read_manifest
from spectrum.features.vit import embed, extract, load_model
from spectrum.imageops import to_vit_input

ROOT = Path(__file__).parents[2]
MPS = torch.backends.mps.is_available()
pytestmark = pytest.mark.slow


def real_or_synthetic(r: int, n: int = 8) -> np.ndarray:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    manifest = cfg.paths.processed / "manifest.parquet"
    cond = next(c for c in cfg.conditions if c.resolution == r and c.jpeg_quality is None)
    if (ROOT / manifest).exists() and (
        ROOT / cfg.paths.processed / "images" / f"{cond.id}.json"
    ).exists():
        df = read_manifest(ROOT / manifest)
        arr = load_condition(ROOT / cfg.paths.processed / "images", cond, df)
        rows = np.linspace(0, len(arr) - 1, n).astype(int)
        return np.ascontiguousarray(arr[rows])
    size = n * r * r * 3
    stream = b"".join(hashlib.sha256(f"vit{i}".encode()).digest() for i in range(size // 32 + 1))
    return np.frombuffer(stream[:size], dtype=np.uint8).reshape(n, r, r, 3).copy()


@pytest.fixture(scope="module", params=["clip", "imagenet"])
def cpu_model(request):
    return request.param, *load_model(request.param, "cpu")


def test_real_model_gives_768d_finite_distinct_features(cpu_model):
    _, model, mean, std, info = cpu_model
    batch = np.stack([to_vit_input(a) for a in real_or_synthetic(128)])
    out = embed(model, batch, mean, std, "cpu")
    assert out.shape == (len(batch), 768)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert np.linalg.matrix_rank(out) == len(batch)
    assert info["model"].startswith("vit_base_patch16")


def test_clip_uses_pre_projection_cls():
    model, *_ = load_model("clip", "cpu")
    assert model.num_features == 768
    head = model.get_submodule("head")  # the 512-d projection we deliberately skip (D-004)
    assert isinstance(head, torch.nn.Linear)
    assert head.out_features == 512


@pytest.mark.skipif(not MPS, reason="MPS not available")
def test_mps_matches_cpu(cpu_model):
    branch, model, mean, std, _ = cpu_model
    batch = np.stack([to_vit_input(a) for a in real_or_synthetic(128)])
    cpu = embed(model, batch, mean, std, "cpu")
    mps_model, *_ = load_model(branch, "mps")
    mps = embed(mps_model, batch, mean, std, "mps")
    assert np.abs(cpu - mps).max() < 1e-3


@pytest.mark.skipif(not MPS, reason="MPS not available")
def test_extract_parity_on_low_resolution_inputs(cpu_model):
    branch, model, mean, std, _ = cpu_model
    small = real_or_synthetic(32)
    cpu = extract(model, small, mean, std, "cpu", batch_size=4)
    mps_model, *_ = load_model(branch, "mps")
    mps = extract(mps_model, small, mean, std, "mps", batch_size=4)
    assert np.abs(cpu - mps).max() < 1e-3
