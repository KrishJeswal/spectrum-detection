from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from spectrum.data.dedup import dedup_exact
from spectrum.data.split import balanced_sample

# Labels come from folder names, never from the 140k CSVs, which encode 1 = real.
PRIMARY_TRAIN: dict[str, int] = {
    "manjilkarki/Dataset/Train/Real": 0,
    "manjilkarki/Dataset/Train/Fake": 1,
}
X140K_TEST: dict[str, int] = {
    "xhlulu140k/real_vs_fake/real-vs-fake/test/real": 0,
    "xhlulu140k/real_vs_fake/real-vs-fake/test/fake": 1,
}


class RawImage(NamedTuple):
    rel_path: str
    label: int


def scan(raw_root: Path, folders: Mapping[str, int]) -> list[RawImage]:
    out = []
    for rel, label in folders.items():
        d = raw_root / rel
        if not d.is_dir():
            raise FileNotFoundError(f"source folder missing: {d.as_posix()}")
        out += [
            RawImage(f"{rel}/{p.name}", label)
            for p in d.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
        ]
    return sorted(out)


def select_xtest(md5s: Sequence[str], labels: Sequence[int], n: int, seed: int) -> list[int]:
    keep = dedup_exact(md5s, labels)
    picked = balanced_sample([md5s[i] for i in keep], [labels[i] for i in keep], n, seed)
    return [keep[j] for j in picked]
