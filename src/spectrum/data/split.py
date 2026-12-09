import hashlib
from collections.abc import Mapping, Sequence

# All randomness is sha256 of (seed, domain, md5) rather than a numpy Generator, so splits are
# identical across numpy versions and platforms and don't depend on input order (D-027).

CLASS_NAMES = ("real", "fake")


def _digest(seed: int, domain: str, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:{domain}:{key}".encode()).digest()


def _check(md5s: Sequence[str], *others: Sequence[object]) -> None:
    if any(len(o) != len(md5s) for o in others):
        raise ValueError(f"length mismatch: {[len(md5s), *map(len, others)]}")
    if len(set(md5s)) != len(md5s):
        raise ValueError("duplicate md5s: run dedup_exact first")


def assign_pools(
    md5s: Sequence[str], group_ids: Sequence[int], sizes: Mapping[str, int], seed: int
) -> list[str]:
    _check(md5s, group_ids)
    group_key: dict[int, str] = {}
    for m, g in zip(md5s, group_ids, strict=True):
        if g not in group_key or m < group_key[g]:
            group_key[g] = m
    total = sum(sizes.values())
    bounds, acc = [], 0
    for name, n in sizes.items():
        acc += n
        bounds.append((acc, name))
    pool: dict[int, str] = {}
    for g, key in group_key.items():
        # Exact integer form of u = x / 2**64 < acc / total (no float rounding to 1.0).
        x = int.from_bytes(_digest(seed, "group", key)[:8])
        pool[g] = next(name for b, name in bounds if x * total < b * 2**64)
    return [pool[g] for g in group_ids]


def _take(
    md5s: Sequence[str], labels: Sequence[int], idx: Sequence[int], n: int, seed: int, where: str
) -> list[int]:
    if n % 2:
        raise ValueError(f"{where}size {n} must be even for a 50/50 split")
    chosen: list[int] = []
    for y, cls in enumerate(CLASS_NAMES):
        cands = sorted(
            (i for i in idx if labels[i] == y), key=lambda i: _digest(seed, "image", md5s[i])
        )
        if len(cands) < n // 2:
            raise ValueError(f"{where}needs {n // 2} {cls} images, only {len(cands)} available")
        chosen += cands[: n // 2]
    return sorted(chosen)


def balanced_sample(md5s: Sequence[str], labels: Sequence[int], n: int, seed: int) -> list[int]:
    _check(md5s, labels)
    if any(y not in (0, 1) for y in labels):
        raise ValueError("label must be 0 (real) or 1 (fake)")
    return _take(md5s, labels, range(len(md5s)), n, seed, "")


def group_split(
    md5s: Sequence[str],
    labels: Sequence[int],
    group_ids: Sequence[int],
    sizes: Mapping[str, int],
    seed: int,
) -> list[str | None]:
    _check(md5s, labels, group_ids)
    if any(y not in (0, 1) for y in labels):
        raise ValueError("label must be 0 (real) or 1 (fake)")
    pools = assign_pools(md5s, group_ids, sizes, seed)
    out: list[str | None] = [None] * len(md5s)
    for name, n in sizes.items():
        idx = [i for i, p in enumerate(pools) if p == name]
        for i in _take(md5s, labels, idx, n, seed, f"{name}: "):
            out[i] = name
    return out
