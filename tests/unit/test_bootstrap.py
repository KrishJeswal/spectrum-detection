import numpy as np
import pytest

from spectrum.eval.bootstrap import bootstrap_ci, cluster_weights, paired_delta
from spectrum.eval.metrics import auc, eer


def data(n_items=400, copies=1, seed=0, shift=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_items)
    s = rng.normal(y * shift, 1.0)
    groups = np.arange(n_items)
    return np.repeat(y, copies), np.repeat(s, copies), np.repeat(groups, copies)


def test_cluster_weights_shape_and_group_sharing():
    groups = np.array([5, 5, 7, 9, 9, 9, 2])
    w = cluster_weights(groups, n_boot=50, seed=0)
    assert w.shape == (50, 7)
    assert np.allclose(w[:, 0], w[:, 1])
    assert np.allclose(w[:, 3], w[:, 5])
    per_group = w[:, [0, 2, 3, 6]]
    assert np.allclose(per_group.sum(axis=1), 4)
    assert (w >= 0).all()
    assert np.allclose(w, np.round(w))


def test_cluster_weights_are_seeded():
    groups = np.arange(30) // 3
    assert np.array_equal(cluster_weights(groups, 20, 1), cluster_weights(groups, 20, 1))
    assert not np.array_equal(cluster_weights(groups, 20, 1), cluster_weights(groups, 20, 2))


def test_weights_do_not_depend_on_chunking(monkeypatch):
    from spectrum.eval import bootstrap

    groups = np.arange(40) // 2
    full = cluster_weights(groups, 30, 3)
    monkeypatch.setattr(bootstrap, "_CHUNK", 7)
    assert np.array_equal(cluster_weights(groups, 30, 3), full)


def test_ci_brackets_the_point_estimate():
    y, s, g = data()
    w = cluster_weights(g, 400, 0)
    out = bootstrap_ci(y, s, w, threshold=0.5, level=0.95)
    for m, fn in (("auc", auc), ("eer", eer)):
        assert out[m] == pytest.approx(fn(y, s))
        assert out[f"{m}_lo"] < out[m] < out[f"{m}_hi"]
    assert out["acc_lo"] < out["acc"] < out["acc_hi"]


def test_cluster_bootstrap_widens_for_duplicated_items():
    # Each item copied 5x: the row bootstrap pretends there are 5x the data, the cluster
    # bootstrap does not (width ratio ~ sqrt 5).
    y, s, g = data(copies=5)
    clustered = bootstrap_ci(y, s, cluster_weights(g, 500, 0), 0.5, 0.95)
    rows = bootstrap_ci(y, s, cluster_weights(np.arange(len(y)), 500, 0), 0.5, 0.95)
    ratio = (clustered["auc_hi"] - clustered["auc_lo"]) / (rows["auc_hi"] - rows["auc_lo"])
    assert 1.7 < ratio < 2.9


def test_paired_delta_identical_scores_is_exactly_zero():
    y, s, g = data()
    out = paired_delta(y, s, s, cluster_weights(g, 200, 0), 0.95)
    assert out == {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_le_0": 1.0}


def test_paired_delta_detects_a_small_consistent_gain():
    rng = np.random.default_rng(1)
    y, s, g = data(n_items=3000)
    better = s + 0.15 * (2 * y - 1) + rng.normal(0, 0.05, len(s))
    w = cluster_weights(g, 500, 0)
    out = paired_delta(y, better, s, w, 0.95)
    assert out["delta"] == pytest.approx(auc(y, better) - auc(y, s))
    assert 0 < out["lo"] < out["delta"] < out["hi"]
    assert out["p_le_0"] == 0.0
    # Pairing removes the shared noise: far narrower than two independent CIs combined.
    a = bootstrap_ci(y, better, w, 0.5, 0.95)
    b = bootstrap_ci(y, s, w, 0.5, 0.95)
    unpaired = np.hypot(a["auc_hi"] - a["auc_lo"], b["auc_hi"] - b["auc_lo"])
    assert out["hi"] - out["lo"] < 0.5 * unpaired


def test_level_must_be_a_probability():
    y, s, g = data(n_items=50)
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci(y, s, cluster_weights(g, 10, 0), 0.5, 1.5)
