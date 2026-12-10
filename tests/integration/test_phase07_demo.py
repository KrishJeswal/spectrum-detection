import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrum.config import load_config
from spectrum.data.degrade import load_condition
from spectrum.data.manifest import read_manifest
from spectrum.demo import ClipEmbedder, analyse, load_references
from spectrum.features.dct import dct_features
from spectrum.features.store import load_features
from spectrum.scorer import predict_logit

ROOT = Path(__file__).parents[2]
pytestmark = pytest.mark.slow


def test_demo_features_reproduce_the_pipeline_on_real_test_faces():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    images = ROOT / cfg.paths.processed / "images"
    manifest_path = ROOT / cfg.paths.processed / "manifest.parquet"
    cond = next(c for c in cfg.conditions if c.id == "r64_q75")
    if not manifest_path.exists() or not (images / f"{cond.id}.json").exists():
        pytest.skip("needs the built dataset and extracted features")
    df = read_manifest(manifest_path)
    arr = load_condition(images, cond, df)
    clip = np.asarray(load_features(ROOT / cfg.paths.features, "clip", cond, df, images))
    dct = np.asarray(load_features(ROOT / cfg.paths.features, "dct", cond, df, images))
    model = json.loads((ROOT / "results" / "demo" / "fusion_scorer.json").read_text())
    entry = model["conditions"][cond.id]
    emb = ClipEmbedder()
    for i in np.flatnonzero(df["split"].to_numpy() == "test")[:4]:
        face = np.asarray(arr[i])
        demo = np.concatenate([dct_features(face), emb(face)])
        pipeline = np.concatenate([dct[i], clip[i]])
        # Stored CLIP features were extracted on MPS; the demo runs on CPU.
        assert np.abs(demo[442:] - pipeline[442:]).max() < 1e-3
        assert np.abs(demo[:442] - pipeline[:442]).max() < 1e-5
        assert predict_logit(entry, demo) == pytest.approx(predict_logit(entry, pipeline), abs=1e-3)


def test_an_uploaded_source_jpeg_is_scored_like_the_pipeline_scored_it():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    images = ROOT / cfg.paths.processed / "images"
    manifest_path = ROOT / cfg.paths.processed / "manifest.parquet"
    cond = next(c for c in cfg.conditions if c.id == "r64_q75")
    if not manifest_path.exists() or not (images / f"{cond.id}.json").exists():
        pytest.skip("needs the built dataset and extracted features")
    df = read_manifest(manifest_path)
    arr = load_condition(images, cond, df)
    clip = np.asarray(load_features(ROOT / cfg.paths.features, "clip", cond, df, images))
    dct = np.asarray(load_features(ROOT / cfg.paths.features, "dct", cond, df, images))
    model = json.loads((ROOT / "results" / "demo" / "fusion_scorer.json").read_text())
    refs = load_references(ROOT / "results" / "figures")
    emb = ClipEmbedder()
    for i in np.flatnonzero(df["split"].to_numpy() == "test")[:4]:
        source = ROOT / cfg.paths.raw / df["orig_path"][int(i)]
        with Image.open(source) as upload:
            out = analyse(upload, cond, refs, model, emb)
        assert np.array_equal(out["degraded"], np.asarray(arr[i]))
        logit = predict_logit(model["conditions"][cond.id], np.concatenate([dct[i], clip[i]]))
        assert out["score"] == pytest.approx(1 / (1 + np.exp(-logit)), abs=1e-4)
