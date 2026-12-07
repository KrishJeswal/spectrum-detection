import hashlib
import itertools
import re
from collections.abc import Sequence
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

_HEX64 = re.compile(r"[0-9a-f]{16}")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash_image(im: Image.Image) -> str:
    # imagehash resizes with its own LANCZOS; that's provenance only, never a model input,
    # so it doesn't break the single-resize rule in imageops.
    return str(imagehash.phash(im))


def phash_of(path: Path) -> str:
    with Image.open(path) as im:
        return phash_image(im)


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def dedup_exact(md5s: Sequence[str], labels: Sequence[int]) -> list[int]:
    if len(md5s) != len(labels):
        raise ValueError(f"length mismatch: {len(md5s)} md5s, {len(labels)} labels")
    seen_labels: dict[str, set[int]] = {}
    first: dict[str, int] = {}
    for i, (m, y) in enumerate(zip(md5s, labels, strict=True)):
        seen_labels.setdefault(m, set()).add(y)
        first.setdefault(m, i)
    return sorted(i for m, i in first.items() if len(seen_labels[m]) == 1)


def _parse(hashes: Sequence[str]) -> np.ndarray:
    for h in hashes:
        if not _HEX64.fullmatch(h):
            raise ValueError(f"not a 64-bit hex hash: {h!r}")
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def _find(parent: list[int], i: int) -> int:
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def phash_groups(hashes: Sequence[str], max_distance: int) -> list[int]:
    if not hashes:
        return []
    uniq, inverse = np.unique(_parse(hashes), return_inverse=True)
    parent = list(range(len(uniq)))

    if max_distance >= 64:
        parent = [0] * len(uniq)
    else:
        # Pigeonhole: two hashes within distance d agree exactly on at least one of d+1
        # disjoint bit chunks, so only hashes sharing a chunk value need comparing.
        edges = np.linspace(0, 64, max_distance + 2).astype(int)
        for lo, hi in itertools.pairwise(edges):
            keys = (uniq >> np.uint64(lo)) & np.uint64((1 << int(hi - lo)) - 1)
            order = np.argsort(keys, kind="stable")
            starts = np.flatnonzero(np.r_[True, keys[order][1:] != keys[order][:-1], True])
            for s, e in itertools.pairwise(starts):
                if e - s < 2:
                    continue
                idx = order[s:e]
                sub = uniq[idx]
                dist = np.bitwise_count(sub[:, None] ^ sub[None, :])
                for i, j in zip(*np.nonzero(np.triu(dist <= max_distance, 1)), strict=True):
                    ri, rj = _find(parent, int(idx[i])), _find(parent, int(idx[j]))
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)

    relabel: dict[int, int] = {}
    return [relabel.setdefault(_find(parent, int(u)), len(relabel)) for u in inverse]
