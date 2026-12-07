import hashlib
import io
from pathlib import Path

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
    return raw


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
