from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

AC3_MAX_GAP = 0.15
NOISY_ABOVE = 20.0
BLURRY_BELOW = 3.0


class BalanceRow(TypedDict):
    split: str
    n_real: int
    n_fake: int
    median_real: float
    median_fake: float
    gap: float
    share_noisy_real: float
    share_noisy_fake: float
    share_blurry_real: float
    share_blurry_fake: float
    ac3_pass: bool | None


def lap_mean_array(gray: np.ndarray) -> float:
    if gray.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale array, got shape {gray.shape}")
    if min(gray.shape) < 3:
        raise ValueError(f"image must be at least 3x3, got {gray.shape}")
    # Integer arithmetic keeps the value bit-exact across CPUs, so the manifest hash is stable.
    a = gray.astype(np.int64)
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    return int(lap.sum()) / lap.size


def lap_mean(path: Path) -> float:
    with Image.open(path) as im:
        return lap_mean_array(np.asarray(im.convert("L")))


def median_gap(median_real: float, median_fake: float) -> float:
    lo = min(median_real, median_fake)
    diff = abs(median_real - median_fake)
    if diff == 0:
        return 0.0
    return diff / lo if lo > 0 else float("inf")


def balance_report(
    splits: Sequence[str | None],
    labels: Sequence[int],
    lap: Sequence[float],
    ac3_splits: Collection[str],
) -> list[BalanceRow]:
    order = list(dict.fromkeys(s for s in splits if s is not None))
    s_arr = np.array([s or "" for s in splits])
    y_arr = np.asarray(labels)
    l_arr = np.asarray(lap, dtype=np.float64)
    rows: list[BalanceRow] = []
    for name in order:
        real = l_arr[(s_arr == name) & (y_arr == 0)]
        fake = l_arr[(s_arr == name) & (y_arr == 1)]
        for cls, v in (("real", real), ("fake", fake)):
            if v.size == 0:
                raise ValueError(f"{name}: no {cls} images")
        mr, mf = float(np.median(real)), float(np.median(fake))
        gap = median_gap(mr, mf)
        rows.append(
            BalanceRow(
                split=name,
                n_real=int(real.size),
                n_fake=int(fake.size),
                median_real=mr,
                median_fake=mf,
                gap=gap,
                share_noisy_real=float((real > NOISY_ABOVE).mean()),
                share_noisy_fake=float((fake > NOISY_ABOVE).mean()),
                share_blurry_real=float((real < BLURRY_BELOW).mean()),
                share_blurry_fake=float((fake < BLURRY_BELOW).mean()),
                ac3_pass=(gap < AC3_MAX_GAP) if name in ac3_splits else None,
            )
        )
    return rows


def format_report(rows: Sequence[BalanceRow]) -> str:
    head = (
        f"{'split':<7}{'n_real':>8}{'n_fake':>8}{'med_R':>8}{'med_F':>8}{'gap':>8}"
        f"{'noisy_R':>9}{'noisy_F':>9}{'blur_R':>8}{'blur_F':>8}  AC3"
    )
    lines = [head]
    for r in rows:
        verdict = {True: "PASS", False: "FAIL", None: "report-only"}[r["ac3_pass"]]
        lines.append(
            f"{r['split']:<7}{r['n_real']:>8}{r['n_fake']:>8}"
            f"{r['median_real']:>8.2f}{r['median_fake']:>8.2f}{r['gap']:>8.1%}"
            f"{r['share_noisy_real']:>9.1%}{r['share_noisy_fake']:>9.1%}"
            f"{r['share_blurry_real']:>8.1%}{r['share_blurry_fake']:>8.1%}  {verdict}"
        )
    return "\n".join(lines) + "\n"
