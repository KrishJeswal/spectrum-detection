import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrum.data.dedup import dedup_exact, md5_of, phash_groups, phash_image


def phash_of(path: Path) -> str:
    with Image.open(path) as im:
        return phash_image(im)


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:256, 0:256].astype(np.float64)
    img = np.zeros((256, 256, 3))
    for _ in range(6):
        cy, cx = rng.uniform(0, 256, 2)
        r = rng.uniform(20, 80)
        img += (
            rng.uniform(0, 255, 3)
            * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * r * r))[..., None]
        )
    return np.clip(img, 0, 255).astype(np.uint8)


def save_jpeg(arr: np.ndarray, path: Path, quality: int = 75) -> Path:
    Image.fromarray(arr).save(path, format="JPEG", quality=quality)
    return path


def brute_groups(hashes: list[str], d: int) -> list[int]:
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if hamming(hashes[i], hashes[j]) <= d:
                parent[find(j)] = find(i)
    roots = [find(i) for i in range(n)]
    relabel: dict[int, int] = {}
    return [relabel.setdefault(r, len(relabel)) for r in roots]


def flip(h: str, bits: list[int]) -> str:
    v = int(h, 16)
    for b in bits:
        v ^= 1 << b
    return f"{v:016x}"


def test_md5_of_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"spectrum" * 1000)
    assert md5_of(p) == hashlib.md5(b"spectrum" * 1000).hexdigest()


def test_phash_of_is_64_bit_hex_and_stable(tmp_path):
    p = save_jpeg(scene(0), tmp_path / "a.jpg")
    h = phash_of(p)
    assert len(h) == 16
    int(h, 16)
    assert phash_of(p) == h


def test_phash_reencoded_copy_is_near_and_other_scene_is_far(tmp_path):
    a = phash_of(save_jpeg(scene(0), tmp_path / "a.jpg", 90))
    a2 = phash_of(save_jpeg(scene(0), tmp_path / "a2.jpg", 50))
    b = phash_of(save_jpeg(scene(1), tmp_path / "b.jpg", 90))
    assert hamming(a, a2) <= 4
    assert hamming(a, b) > 10


def test_phash_ignores_mode_differences(tmp_path):
    arr = scene(3)
    Image.fromarray(arr).save(tmp_path / "rgb.png")
    Image.fromarray(arr).convert("RGBA").save(tmp_path / "rgba.png")
    assert phash_of(tmp_path / "rgb.png") == phash_of(tmp_path / "rgba.png")


def test_hamming():
    assert hamming("0" * 16, "f" * 16) == 64
    assert hamming("0" * 16, "0" * 15 + "3") == 2


def test_dedup_exact_keeps_first_occurrence_in_order():
    md5s = ["a", "b", "a", "c", "b", "a"]
    assert dedup_exact(md5s, [0, 1, 0, 1, 1, 0]) == [0, 1, 3]


def test_dedup_exact_drops_every_copy_when_labels_conflict():
    md5s = ["a", "b", "a", "c"]
    assert dedup_exact(md5s, [0, 1, 1, 0]) == [1, 3]


def test_dedup_exact_without_duplicates_keeps_all():
    assert dedup_exact(["x", "y", "z"], [0, 0, 1]) == [0, 1, 2]


def test_dedup_exact_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        dedup_exact(["a"], [0, 1])


def test_groups_link_at_threshold_but_not_beyond():
    base = "0123456789abcdef"
    at = flip(base, [0, 9, 30, 63])
    beyond = flip(base, [1, 10, 31, 50, 62])
    assert phash_groups([base, at, beyond], 4) == [0, 0, 1]


def test_groups_are_transitive():
    a = "0" * 16
    b = flip(a, [0, 1, 2, 3])
    c = flip(b, [10, 11, 12, 13])
    assert hamming(a, c) == 8
    assert phash_groups([a, b, c], 4) == [0, 0, 0]


def test_identical_hashes_share_a_group_and_ids_follow_first_appearance():
    a, b = "f" * 16, "0" * 16
    assert phash_groups([b, a, b, a, flip(a, [5])], 4) == [0, 1, 0, 1, 1]


def test_distance_zero_groups_only_identical_hashes():
    a = "0" * 16
    assert phash_groups([a, flip(a, [7]), a], 0) == [0, 1, 0]


def test_distance_64_puts_everything_in_one_group():
    assert phash_groups(["0" * 16, "f" * 16, "0f" * 8], 64) == [0, 0, 0]


def test_empty_input():
    assert phash_groups([], 4) == []


@pytest.mark.parametrize("bad", ["123", "g" * 16, "0x" + "0" * 14])
def test_invalid_hash_is_rejected(bad):
    with pytest.raises(ValueError, match="hash"):
        phash_groups(["0" * 16, bad], 4)


@pytest.mark.parametrize(("seed", "d"), [(0, 4), (1, 4), (2, 2), (3, 7), (4, 0)])
def test_groups_match_brute_force_oracle(seed, d):
    rng = np.random.default_rng(seed)
    bases = [f"{int(v):016x}" for v in rng.integers(0, 2**64, 40, dtype=np.uint64)]
    hashes = list(bases)
    for _ in range(160):
        src = hashes[int(rng.integers(len(hashes)))]
        k = int(rng.integers(0, d + 3))
        hashes.append(flip(src, [int(b) for b in rng.choice(64, k, replace=False)]))
    order = rng.permutation(len(hashes))
    hashes = [hashes[i] for i in order]
    assert phash_groups(hashes, d) == brute_groups(hashes, d)


def test_end_to_end_on_files(tmp_path):
    files = [
        save_jpeg(scene(0), tmp_path / "a.jpg", 90),
        save_jpeg(scene(0), tmp_path / "a_q50.jpg", 50),
        save_jpeg(scene(1), tmp_path / "b.jpg", 90),
    ]
    (tmp_path / "a_copy.jpg").write_bytes(files[0].read_bytes())
    files.append(tmp_path / "a_copy.jpg")
    keep = dedup_exact([md5_of(f) for f in files], [1, 1, 1, 1])
    assert keep == [0, 1, 2]
    groups = phash_groups([phash_of(files[i]) for i in keep], 4)
    assert groups == [0, 0, 1]
