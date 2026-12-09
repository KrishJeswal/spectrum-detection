import numpy as np
import pytest
import timm
import torch

from spectrum.features.registry import VIT_MODELS
from spectrum.features.vit import embed, extract, load_model, normalisation, pick_device
from spectrum.imageops import to_vit_input


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, depth=2).eval()
    mean, std = normalisation(model)
    return model, mean, std


def images(n: int, r: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, r, r, 3), dtype=np.uint8)


def test_model_registry_matches_d004():
    assert VIT_MODELS == {
        "clip": "vit_base_patch16_clip_224.openai",
        "imagenet": "vit_base_patch16_224.augreg_in21k_ft_in1k",
    }


def test_embed_equals_manual_timm_pipeline(tiny):
    model, mean, std = tiny
    batch = images(3, 224)
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    with torch.inference_mode():
        ref = model.forward_head(model.forward_features(x), pre_logits=True).numpy()
    out = embed(model, batch, mean, std, "cpu")
    assert out.dtype == np.float32
    assert out.shape == (3, model.num_features)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_extract_resizes_with_shared_imageops(tiny):
    model, mean, std = tiny
    small = images(4, 32, seed=1)
    out = extract(model, small, mean, std, "cpu", batch_size=4)
    ref = embed(model, np.stack([to_vit_input(a) for a in small]), mean, std, "cpu")
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


def test_extract_is_batch_size_invariant(tiny):
    model, mean, std = tiny
    small = images(5, 64, seed=2)
    one = extract(model, small, mean, std, "cpu", batch_size=1)
    three = extract(model, small, mean, std, "cpu", batch_size=3)
    assert one.shape == (5, model.num_features)
    np.testing.assert_allclose(one, three, rtol=1e-4, atol=1e-5)


def test_extract_reports_progress(tiny):
    model, mean, std = tiny
    seen: list[int] = []
    extract(model, images(5, 32), mean, std, "cpu", batch_size=2, progress=seen.append)
    assert seen == [2, 2, 1]


def test_extract_rejects_bad_input(tiny):
    model, mean, std = tiny
    with pytest.raises(ValueError, match="uint8"):
        extract(model, images(2, 32).astype(np.float32), mean, std, "cpu")
    with pytest.raises(ValueError, match="square"):
        extract(model, images(2, 32)[:, :, :16], mean, std, "cpu")


@pytest.mark.parametrize(
    ("branch", "mean"),
    [("clip", (0.48145466, 0.4578275, 0.40821073)), ("imagenet", (0.5, 0.5, 0.5))],
)
def test_load_model_architecture_without_weights(branch, mean):
    model, m, s, info = load_model(branch, "cpu", pretrained=False)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert model.num_features == 768
    np.testing.assert_allclose(m, mean, rtol=1e-6)
    assert len(s) == 3
    assert info["model"] == VIT_MODELS[branch]
    assert info["timm"] == timm.__version__
    assert info["torch"] == torch.__version__
    assert info["pre_logits"] is True
    out = embed(model, images(1, 224), m, s, "cpu")
    assert out.shape == (1, 768)


def test_load_model_unknown_branch():
    with pytest.raises(ValueError, match="branch"):
        load_model("dct", "cpu", pretrained=False)


def test_pick_device():
    assert pick_device("cpu") == "cpu"
    assert pick_device("auto") == ("mps" if torch.backends.mps.is_available() else "cpu")
    with pytest.raises(ValueError, match="device"):
        pick_device("tpu")


def test_pick_device_mps_unavailable(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device("auto") == "cpu"
    with pytest.raises(ValueError, match="mps"):
        pick_device("mps")
