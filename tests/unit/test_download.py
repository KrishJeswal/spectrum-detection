from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.data import download
from spectrum.data.download import (
    DATASETS,
    Dataset,
    DownloadError,
    download_dataset,
    verify,
)

ROOT = Path(__file__).parents[2]
DEFAULT = ROOT / "configs" / "default.yaml"
runner = CliRunner()

TINY = Dataset(name="tiny", handle="owner/tiny", expected={"a/Real": 2, "a/Fake": 3})


def populate(root: Path, expected: dict[str, int], extra: int = 0) -> None:
    for rel, n in expected.items():
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n + extra):
            (d / f"{i}.jpg").write_bytes(b"x")


def fake_fetch(extra: int = 0, calls: list[str] | None = None) -> Callable[[str, Path], None]:
    def fetch(handle: str, out: Path) -> None:
        if calls is not None:
            calls.append(handle)
        assert not out.exists() or not any(out.iterdir())
        populate(out, TINY.expected, extra)

    return fetch


def test_verify_complete_tree_has_no_problems(tmp_path):
    populate(tmp_path, TINY.expected)
    assert verify(tmp_path, TINY) == []


def test_verify_ignores_non_jpeg_files_and_counts_uppercase_suffix(tmp_path):
    populate(tmp_path, {"a/Real": 1, "a/Fake": 3})
    (tmp_path / "a/Real/1.JPG").write_bytes(b"x")
    (tmp_path / "a/Real/notes.txt").write_text("x")
    assert verify(tmp_path, TINY) == []


def test_verify_names_missing_dir_and_wrong_count(tmp_path):
    populate(tmp_path, {"a/Real": 1})
    problems = verify(tmp_path, TINY)
    assert len(problems) == 2
    assert any("a/Real" in p and "1" in p and "2" in p for p in problems)
    assert any("a/Fake" in p and "missing" in p for p in problems)


def test_absent_dataset_is_downloaded_and_renamed_into_place(tmp_path):
    calls: list[str] = []
    assert download_dataset(tmp_path, TINY, fake_fetch(calls=calls)) == "downloaded"
    assert calls == ["owner/tiny"]
    assert verify(tmp_path / "tiny", TINY) == []
    assert not (tmp_path / ".tiny.partial").exists()


def test_complete_dataset_is_skipped(tmp_path):
    populate(tmp_path / "tiny", TINY.expected)
    calls: list[str] = []
    assert download_dataset(tmp_path, TINY, fake_fetch(calls=calls)) == "present"
    assert calls == []


def test_incomplete_dataset_is_refused_without_force(tmp_path):
    populate(tmp_path / "tiny", {"a/Real": 2})
    calls: list[str] = []
    with pytest.raises(DownloadError, match=r"a/Fake.*--force"):
        download_dataset(tmp_path, TINY, fake_fetch(calls=calls))
    assert calls == []
    assert (tmp_path / "tiny/a/Real/0.jpg").exists()


def test_force_replaces_existing_dataset(tmp_path):
    populate(tmp_path / "tiny", {"a/Real": 2})
    (tmp_path / "tiny/stale.txt").write_text("old")
    assert download_dataset(tmp_path, TINY, fake_fetch(), force=True) == "downloaded"
    assert verify(tmp_path / "tiny", TINY) == []
    assert not (tmp_path / "tiny/stale.txt").exists()


def test_bad_download_leaves_destination_untouched(tmp_path):
    with pytest.raises(DownloadError, match=r"a/Real.*expected 2"):
        download_dataset(tmp_path, TINY, fake_fetch(extra=1))
    assert not (tmp_path / "tiny").exists()


def test_bad_forced_download_keeps_the_old_copy(tmp_path):
    populate(tmp_path / "tiny", TINY.expected)
    with pytest.raises(DownloadError):
        download_dataset(tmp_path, TINY, fake_fetch(extra=1), force=True)
    assert verify(tmp_path / "tiny", TINY) == []


def test_stale_partial_from_an_interrupted_run_is_cleared(tmp_path):
    partial = tmp_path / ".tiny.partial"
    populate(partial, {"a/Real": 7})
    assert download_dataset(tmp_path, TINY, fake_fetch()) == "downloaded"
    assert verify(tmp_path / "tiny", TINY) == []


def test_raw_root_is_created(tmp_path):
    raw = tmp_path / "does/not/exist"
    assert download_dataset(raw, TINY, fake_fetch()) == "downloaded"


def test_registry_matches_s1_counts():
    mk = DATASETS["manjilkarki"]
    assert mk.handle == "manjilkarki/deepfake-and-real-images"
    assert sum(mk.expected.values()) == 190_335
    assert mk.expected["Dataset/Train/Real"] == mk.expected["Dataset/Train/Fake"] == 70_001
    x = DATASETS["xhlulu140k"]
    assert x.handle == "xhlulu/140k-real-and-fake-faces"
    assert sum(x.expected.values()) == 140_000
    assert x.expected["real_vs_fake/real-vs-fake/test/fake"] == 10_000


def test_kaggle_fetch_wraps_library_errors(tmp_path, monkeypatch):
    import kagglehub
    from kagglehub.exceptions import UnauthenticatedError

    def boom(*_args, **_kwargs):
        raise UnauthenticatedError("no token")

    monkeypatch.setattr(kagglehub, "dataset_download", boom)
    with pytest.raises(DownloadError, match=r"owner/x.*no token"):
        download.kaggle_fetch("owner/x", tmp_path / "out")


def test_kaggle_fetch_downloads_into_output_dir(tmp_path, monkeypatch):
    import kagglehub

    seen: dict[str, object] = {}

    def fake(handle, **kwargs):
        seen.update(handle=handle, **kwargs)
        return kwargs["output_dir"]

    monkeypatch.setattr(kagglehub, "dataset_download", fake)
    download.kaggle_fetch("owner/x", tmp_path / "out")
    assert seen == {"handle": "owner/x", "output_dir": str(tmp_path / "out")}


@pytest.fixture
def tiny_registry(monkeypatch):
    monkeypatch.setattr(download, "DATASETS", {"tiny": TINY})
    monkeypatch.setattr(download, "kaggle_fetch", fake_fetch())


def config_with_raw(tmp_path: Path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    text = DEFAULT.read_text(encoding="utf-8").replace("raw: data/raw", f"raw: {tmp_path / 'raw'}")
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_cli_download_reports_each_dataset(tmp_path, tiny_registry):
    cfg = config_with_raw(tmp_path)
    first = runner.invoke(app, ["-c", str(cfg), "data", "download"])
    assert first.exit_code == 0, first.output
    assert "tiny: downloaded" in first.output
    second = runner.invoke(app, ["-c", str(cfg), "data", "download"])
    assert second.exit_code == 0
    assert "tiny: present" in second.output


def test_cli_download_error_exits_2(tmp_path, tiny_registry):
    cfg = config_with_raw(tmp_path)
    populate(tmp_path / "raw/tiny", {"a/Real": 1})
    result = runner.invoke(app, ["-c", str(cfg), "data", "download"])
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "--force" in result.output


def test_cli_download_rejects_unknown_dataset(tmp_path, tiny_registry):
    cfg = config_with_raw(tmp_path)
    result = runner.invoke(app, ["-c", str(cfg), "data", "download", "--dataset", "nope"])
    assert result.exit_code == 2
    assert "nope" in result.output


@pytest.mark.slow
def test_real_raw_data_matches_registry():
    raw = ROOT / "data" / "raw"
    if not raw.exists():
        pytest.skip("data/raw not downloaded")
    for ds in DATASETS.values():
        assert verify(raw / ds.name, ds) == []
