from collections.abc import Callable
from typing import Any

import numpy as np
import timm
import torch
from timm.data.config import resolve_model_data_config

from spectrum.features.registry import VIT_MODELS
from spectrum.imageops import VIT_SIZE, to_vit_input

Norm = tuple[tuple[float, float, float], tuple[float, float, float]]


def pick_device(device: str) -> str:
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in {"cpu", "mps"}:
        raise ValueError(f"unknown device {device!r}; use auto, cpu or mps")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device mps requested but not available; use cpu or auto")
    return device


def normalisation(model: torch.nn.Module) -> Norm:
    cfg = resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    return (mean[0], mean[1], mean[2]), (std[0], std[1], std[2])


def load_model(
    branch: str, device: str, pretrained: bool = True
) -> tuple[torch.nn.Module, Any, Any, dict[str, Any]]:
    if branch not in VIT_MODELS:
        raise ValueError(f"unknown ViT branch {branch!r}; choose from {', '.join(VIT_MODELS)}")
    model = timm.create_model(VIT_MODELS[branch], pretrained=pretrained).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    mean, std = normalisation(model)
    info = {
        "model": VIT_MODELS[branch],
        "timm": timm.__version__,
        "torch": torch.__version__,
        "device": device,
        "pre_logits": True,
        "input": f"to_vit_input BICUBIC -> {VIT_SIZE}, no crop",
        "mean": list(mean),
        "std": list(std),
    }
    return model, mean, std, info


def embed(
    model: torch.nn.Module,
    batch: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    device: str,
) -> np.ndarray:
    x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float().div_(255)
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        feats = model.forward_head(model.forward_features((x - m) / s), pre_logits=True)  # type: ignore[operator]
    return feats.float().cpu().numpy()


def extract(
    model: torch.nn.Module,
    images: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    device: str,
    batch_size: int = 64,
    progress: Callable[[int], object] | None = None,
) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        batch = np.stack([to_vit_input(np.asarray(a)) for a in chunk])
        out.append(embed(model, batch, mean, std, device))
        if progress is not None:
            progress(len(chunk))
    return np.concatenate(out).astype(np.float32, copy=False)
