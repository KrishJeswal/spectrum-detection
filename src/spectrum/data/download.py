import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Fetch = Callable[[str, Path], None]


class DownloadError(Exception):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    handle: str
    expected: dict[str, int]


# Per-folder JPEG counts recorded by spike S1 (2026-12-06) on the Kaggle downloads.
DATASETS: dict[str, Dataset] = {
    "manjilkarki": Dataset(
        name="manjilkarki",
        handle="manjilkarki/deepfake-and-real-images",
        expected={
            "Dataset/Train/Real": 70_001,
            "Dataset/Train/Fake": 70_001,
            "Dataset/Validation/Real": 19_787,
            "Dataset/Validation/Fake": 19_641,
            "Dataset/Test/Real": 5_413,
            "Dataset/Test/Fake": 5_492,
        },
    ),
    "xhlulu140k": Dataset(
        name="xhlulu140k",
        handle="xhlulu/140k-real-and-fake-faces",
        expected={
            f"real_vs_fake/real-vs-fake/{split}/{cls}": n
            for split, n in (("train", 50_000), ("valid", 10_000), ("test", 10_000))
            for cls in ("real", "fake")
        },
    ),
}


def _count_jpegs(d: Path) -> int:
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})


def verify(root: Path, ds: Dataset) -> list[str]:
    problems = []
    for rel, n in ds.expected.items():
        d = root / rel
        if not d.is_dir():
            problems.append(f"{rel}: missing")
            continue
        got = _count_jpegs(d)
        if got != n:
            problems.append(f"{rel}: {got} images, expected {n}")
    return problems


def kaggle_fetch(handle: str, out: Path) -> None:
    import kagglehub
    from kagglehub import exceptions as kh

    try:
        kagglehub.dataset_download(handle, output_dir=str(out))
    except (
        OSError,
        kh.UnauthenticatedError,
        kh.CredentialError,
        kh.NotFoundError,
        kh.BackendError,
        kh.DataCorruptionError,
        kh.KaggleEnvironmentError,
    ) as e:
        raise DownloadError(f"{handle}: {e}") from e


def download_dataset(
    raw_root: Path, ds: Dataset, fetch: Fetch, *, force: bool = False
) -> Literal["present", "downloaded"]:
    dest = raw_root / ds.name
    if dest.exists() and not force:
        problems = verify(dest, ds)
        if not problems:
            return "present"
        raise DownloadError(
            f"{dest} exists but is incomplete ({'; '.join(problems)}); rerun with --force"
        )

    # Download beside the destination and rename only after verification, so an
    # interrupted or bad download never replaces a good copy.
    partial = raw_root / f".{ds.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    raw_root.mkdir(parents=True, exist_ok=True)
    fetch(ds.handle, partial)
    problems = verify(partial, ds)
    if problems:
        raise DownloadError(
            f"downloaded {ds.handle} does not match the expected layout "
            f"({'; '.join(problems)}); left in {partial} for inspection"
        )
    if dest.exists():
        shutil.rmtree(dest)
    partial.replace(dest)
    return "downloaded"
