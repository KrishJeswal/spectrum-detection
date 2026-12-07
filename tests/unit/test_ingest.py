import hashlib
from collections import Counter
from pathlib import Path

import pytest

from spectrum.data.download import DATASETS
from spectrum.data.ingest import PRIMARY_TRAIN, X140K_TEST, RawImage, scan, select_xtest

ROOT = Path(__file__).parents[2]


def make(raw: Path, rel: str, names: list[str]) -> None:
    d = raw / rel
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_bytes(n.encode())


def test_scan_labels_from_folder_and_sorts_by_relative_posix_path(tmp_path):
    make(tmp_path, "ds/real", ["b.jpg", "a.jpg"])
    make(tmp_path, "ds/fake", ["c.JPG", "notes.txt"])
    got = scan(tmp_path, {"ds/real": 0, "ds/fake": 1})
    assert got == [
        RawImage("ds/fake/c.JPG", 1),
        RawImage("ds/real/a.jpg", 0),
        RawImage("ds/real/b.jpg", 0),
    ]


def test_scan_missing_folder_names_it(tmp_path):
    make(tmp_path, "ds/real", ["a.jpg"])
    with pytest.raises(FileNotFoundError, match="ds/fake"):
        scan(tmp_path, {"ds/real": 0, "ds/fake": 1})


def test_scan_ignores_subdirectories(tmp_path):
    make(tmp_path, "ds/real", ["a.jpg"])
    (tmp_path / "ds/real/nested.jpg").mkdir()
    assert scan(tmp_path, {"ds/real": 0}) == [RawImage("ds/real/a.jpg", 0)]


def test_source_folders_match_download_registry():
    for folders, ds_name in ((PRIMARY_TRAIN, "manjilkarki"), (X140K_TEST, "xhlulu140k")):
        expected = {f"{ds_name}/{rel}" for rel in DATASETS[ds_name].expected}
        assert set(folders) <= expected


def test_label_convention_is_folder_based_real_0_fake_1():
    for folders in (PRIMARY_TRAIN, X140K_TEST):
        for rel, y in folders.items():
            assert y == (0 if rel.lower().endswith("/real") else 1)
    assert all("/test/" in rel for rel in X140K_TEST)
    assert all("/Train/" in rel for rel in PRIMARY_TRAIN)


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def test_select_xtest_is_balanced_and_drops_exact_duplicates():
    md5s = [md5(f"r{i}") for i in range(30)] + [md5(f"f{i}") for i in range(30)]
    labels = [0] * 30 + [1] * 30
    md5s[1] = md5s[0]
    idx = select_xtest(md5s, labels, 20, seed=0)
    assert Counter(labels[i] for i in idx) == {0: 10, 1: 10}
    assert len({md5s[i] for i in idx}) == 20
    assert not {0, 1} <= set(idx)
    assert idx == sorted(idx)
    assert select_xtest(md5s, labels, 20, seed=0) == idx


def test_select_xtest_too_small_raises():
    with pytest.raises(ValueError, match="real"):
        select_xtest([md5("a"), md5("b")], [0, 1], 4, seed=0)


@pytest.mark.slow
def test_real_x140k_test_scan():
    raw = ROOT / "data" / "raw"
    if not (raw / "xhlulu140k").exists():
        pytest.skip("data/raw not downloaded")
    imgs = scan(raw, X140K_TEST)
    assert Counter(i.label for i in imgs) == {0: 10_000, 1: 10_000}
