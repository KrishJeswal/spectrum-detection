from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from PIL import Image

from spectrum.config import DataConfig
from spectrum.data.balance import BalanceRow, balance_report, lap_mean_array
from spectrum.data.dedup import dedup_exact, md5_of, phash_groups, phash_image
from spectrum.data.manifest import SCHEMA, SPLIT_ORDER, validate
from spectrum.data.split import balanced_sample, group_split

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


class Inspected(NamedTuple):
    md5: str
    phash: str
    lap_mean: float
    width: int
    height: int


def inspect(path: Path) -> Inspected:
    try:
        md5 = md5_of(path)
        with Image.open(path) as im:
            return Inspected(
                md5, phash_image(im), lap_mean_array(np.asarray(im.convert("L"))), *im.size
            )
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read source image {path.as_posix()}: {e}") from e


def _inspect_all(raw_root: Path, images: Sequence[RawImage], workers: int) -> list[Inspected]:
    paths = [raw_root / img.rel_path for img in images]
    if workers <= 1:
        return [inspect(p) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(inspect, paths, chunksize=256))


def _check_sizes(images: Sequence[RawImage], info: Sequence[Inspected], size: int) -> None:
    bad = [
        f"{img.rel_path} is {i.width}x{i.height}, expected {size}x{size}"
        for img, i in zip(images, info, strict=True)
        if (i.width, i.height) != (size, size)
    ]
    if bad:
        more = f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""
        raise ValueError(f"wrong source size: {'; '.join(bad[:5])}{more}")


def image_id(source: str, rel_path: str, label: int) -> str:
    cls = ("real", "fake")[label]
    stem = Path(rel_path).stem.removeprefix(f"{cls}_")
    return f"{'mk' if source == 'primary' else 'x140'}_{cls}_{stem}"


def build_manifest(
    raw_root: Path, data: DataConfig, workers: int
) -> tuple[pl.DataFrame, list[BalanceRow]]:
    prim = scan(raw_root, PRIMARY_TRAIN)
    xt = scan(raw_root, X140K_TEST)
    info = _inspect_all(raw_root, [*prim, *xt], workers)
    _check_sizes([*prim, *xt], info, data.source_size)
    p_info, x_info = info[: len(prim)], info[len(prim) :]

    keep = dedup_exact([i.md5 for i in p_info], [r.label for r in prim])
    p_groups = phash_groups([p_info[i].phash for i in keep], data.phash_max_distance)
    # Fixed train/val/test order: it defines the pool boundaries (D-027).
    sizes = {"train": data.n_train, "val": data.n_val, "test": data.n_test}
    p_split = group_split(
        [p_info[i].md5 for i in keep], [prim[i].label for i in keep], p_groups, sizes, data.seed
    )
    rows = [
        ("primary", s, prim[i], p_info[i], g)
        for i, s, g in zip(keep, p_split, p_groups, strict=True)
        if s is not None
    ]

    x_idx = select_xtest([i.md5 for i in x_info], [r.label for r in xt], data.n_xtest, data.seed)
    x_groups = phash_groups([x_info[i].phash for i in x_idx], data.phash_max_distance)
    offset = max(p_groups, default=-1) + 1
    rows += [
        ("x140k", "xtest", xt[i], x_info[i], offset + g)
        for i, g in zip(x_idx, x_groups, strict=True)
    ]

    rows.sort(key=lambda r: (SPLIT_ORDER.index(r[1]), r[2].rel_path))
    df = pl.DataFrame(
        {
            "image_id": [image_id(src, img.rel_path, img.label) for src, _, img, _, _ in rows],
            "source": [r[0] for r in rows],
            "split": [r[1] for r in rows],
            "label": [r[2].label for r in rows],
            "orig_path": [r[2].rel_path for r in rows],
            "md5": [r[3].md5 for r in rows],
            "phash": [r[3].phash for r in rows],
            "group_id": [r[4] for r in rows],
            "lap_mean": [r[3].lap_mean for r in rows],
        },
        schema=SCHEMA,
    )
    validate(df)
    if df["image_id"].n_unique() != df.height:
        raise ValueError("image_id collision in manifest")
    # Primary and xtest are deduplicated separately; a file present in both would leak.
    if df["md5"].n_unique() != df.height:
        dup = df.filter(pl.col("md5").is_duplicated())["orig_path"].to_list()
        raise ValueError(f"md5 shared between manifest rows: {dup[:4]}")
    report = balance_report(
        df["split"].to_list(), df["label"].to_list(), df["lap_mean"].to_list(), SPLIT_ORDER[:3]
    )
    return df, report
