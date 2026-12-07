import hashlib
from collections import Counter

import numpy as np
import pytest

from spectrum.data.split import assign_pools, balanced_sample, group_split

SIZES = {"train": 40, "val": 10, "test": 20}


def synthetic(n_groups: int, seed: int = 0) -> tuple[list[str], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    md5s, labels, groups = [], [], []
    for g in range(n_groups):
        size = int(rng.choice([1, 1, 1, 2, 3, 6]))
        for _ in range(size):
            md5s.append(hashlib.md5(f"img{len(md5s)}".encode()).hexdigest())
            labels.append(int(rng.integers(2)))
            groups.append(g)
    return md5s, labels, groups


def selected(splits: list[str | None], md5s: list[str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s, m in zip(splits, md5s, strict=True):
        if s is not None:
            out.setdefault(s, set()).add(m)
    return out


def test_exact_counts_and_balance_per_split():
    md5s, labels, groups = synthetic(400)
    splits = group_split(md5s, labels, groups, SIZES, seed=0)
    counts = Counter((s, y) for s, y in zip(splits, labels, strict=True) if s is not None)
    for name, n in SIZES.items():
        assert counts[(name, 0)] == counts[(name, 1)] == n // 2


def test_no_group_spans_splits_even_unselected_members():
    md5s, labels, groups = synthetic(400)
    splits = group_split(md5s, labels, groups, SIZES, seed=0)
    by_group: dict[int, set[str]] = {}
    for s, g in zip(splits, groups, strict=True):
        if s is not None:
            by_group.setdefault(g, set()).add(s)
    assert all(len(v) == 1 for v in by_group.values())


def test_mixed_label_groups_are_kept_whole():
    md5s = [hashlib.md5(f"m{i}".encode()).hexdigest() for i in range(400)]
    labels = [i % 2 for i in range(400)]
    groups = [i // 2 for i in range(400)]
    splits = group_split(md5s, labels, groups, {"a": 20, "b": 20}, seed=3)
    for g in range(200):
        pair = {splits[2 * g], splits[2 * g + 1]} - {None}
        assert len(pair) <= 1


def test_deterministic_and_seed_dependent():
    md5s, labels, groups = synthetic(400)
    a = group_split(md5s, labels, groups, SIZES, seed=0)
    assert group_split(md5s, labels, groups, SIZES, seed=0) == a
    assert group_split(md5s, labels, groups, SIZES, seed=1) != a


def test_independent_of_input_order():
    md5s, labels, groups = synthetic(400)
    base = selected(group_split(md5s, labels, groups, SIZES, seed=0), md5s)
    perm = np.random.default_rng(9).permutation(len(md5s))
    p_md5 = [md5s[i] for i in perm]
    p_lab = [labels[i] for i in perm]
    p_grp = [groups[i] + 1000 for i in perm]
    assert selected(group_split(p_md5, p_lab, p_grp, SIZES, seed=0), p_md5) == base


def test_adding_a_group_does_not_move_existing_groups():
    md5s, _, groups = synthetic(400)
    pool_a = assign_pools(md5s, groups, SIZES, seed=0)
    extra = hashlib.md5(b"newcomer").hexdigest()
    pool_b = assign_pools([*md5s, extra], [*groups, 10_000], SIZES, seed=0)
    assert pool_b[:-1] == pool_a


def test_pools_follow_size_proportions():
    md5s, _, groups = synthetic(6000)
    pools = assign_pools(md5s, groups, SIZES, seed=0)
    n_groups = Counter()
    seen = set()
    for p, g in zip(pools, groups, strict=True):
        if g not in seen:
            seen.add(g)
            n_groups[p] += 1
    total = sum(SIZES.values())
    for name, n in SIZES.items():
        assert abs(n_groups[name] / 6000 - n / total) < 0.03


def test_golden_selection_digest():
    md5s = [hashlib.md5(f"golden{i}".encode()).hexdigest() for i in range(600)]
    labels = [int(m[0], 16) % 2 for m in md5s]
    groups = [i // 3 for i in range(600)]
    splits = group_split(md5s, labels, groups, SIZES, seed=0)
    text = "\n".join(f"{m},{s}" for m, s in sorted(zip(md5s, splits, strict=True)) if s)
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN


GOLDEN = "8629b9f0afea01a7f25ebacc42495942a2ac4fbecad5bbf9dabcf7e756994ff4"


def test_too_few_images_names_split_and_class():
    md5s, labels, groups = synthetic(30)
    with pytest.raises(ValueError, match=r"train.*(real|fake)"):
        group_split(md5s, labels, groups, {"train": 400, "val": 2}, seed=0)


def test_odd_size_rejected():
    md5s, labels, groups = synthetic(50)
    with pytest.raises(ValueError, match="even"):
        group_split(md5s, labels, groups, {"train": 7}, seed=0)


def test_duplicate_md5_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        group_split(["a" * 32, "a" * 32], [0, 1], [0, 1], {"x": 2}, seed=0)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError, match="length"):
        group_split(["a" * 32], [0, 1], [0], {"x": 2}, seed=0)


def test_label_must_be_binary():
    with pytest.raises(ValueError, match="label"):
        group_split(["a" * 32, "b" * 32], [0, 2], [0, 1], {"x": 2}, seed=0)


def test_balanced_sample_counts_order_and_determinism():
    md5s, labels, _ = synthetic(200)
    idx = balanced_sample(md5s, labels, 30, seed=0)
    assert idx == sorted(idx)
    assert Counter(labels[i] for i in idx) == {0: 15, 1: 15}
    assert balanced_sample(md5s, labels, 30, seed=0) == idx
    assert balanced_sample(md5s, labels, 30, seed=1) != idx


def test_balanced_sample_is_a_prefix_of_a_larger_sample():
    md5s, labels, _ = synthetic(200)
    small = {md5s[i] for i in balanced_sample(md5s, labels, 20, seed=0)}
    large = {md5s[i] for i in balanced_sample(md5s, labels, 40, seed=0)}
    assert small < large


def test_balanced_sample_too_few():
    with pytest.raises(ValueError, match="fake"):
        balanced_sample(["a" * 32, "b" * 32, "c" * 32], [0, 0, 1], 4, seed=0)
