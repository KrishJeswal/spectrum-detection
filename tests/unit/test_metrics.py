import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

from spectrum.eval.metrics import (
    accuracy,
    auc,
    batch_metrics,
    eer,
    youden_threshold,
)

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
S = np.array([1.0, 2, 3, 5, 4, 6, 7, 8])


def toy(n=500, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.normal(y * 0.8, 1.0)
    if ties:
        s = np.round(s, 1)
    return y, s


def sklearn_eer(y, s, w=None):
    fpr, tpr, _ = roc_curve(y, s, sample_weight=w)
    fnr = 1 - tpr
    k = int(np.argmax(fpr - fnr >= 0))
    d0, d1 = fpr[k - 1] - fnr[k - 1], fpr[k] - fnr[k]
    t = -d0 / (d1 - d0)
    return fpr[k - 1] + t * (fpr[k] - fpr[k - 1])


def test_known_vertex_case():
    assert auc(Y, S) == pytest.approx(15 / 16)
    assert eer(Y, S) == pytest.approx(0.25)
    assert youden_threshold(Y, S) == 6.0
    assert accuracy(Y, S, 6.0) == pytest.approx(7 / 8)
    assert accuracy(Y, S, 4.0) == pytest.approx(7 / 8)


def test_known_roc_eer_for_gaussians():
    # Equal-variance Gaussians N(0,1) vs N(d,1): EER = Phi(-d/2), AUC = Phi(d/sqrt 2).
    rng = np.random.default_rng(1)
    n, d = 200_000, 1.5
    y = np.r_[np.zeros(n), np.ones(n)].astype(np.int64)
    s = np.r_[rng.normal(0, 1, n), rng.normal(d, 1, n)]
    assert eer(y, s) == pytest.approx(norm.cdf(-d / 2), abs=3e-3)
    assert auc(y, s) == pytest.approx(norm.cdf(d / np.sqrt(2)), abs=3e-3)


def test_perfect_inverted_and_constant_scores():
    assert auc(Y, Y.astype(float)) == 1.0
    assert eer(Y, Y.astype(float)) == 0.0
    assert auc(Y, -Y.astype(float)) == 0.0
    assert eer(Y, -Y.astype(float)) == 1.0
    assert auc(Y, np.zeros(8)) == 0.5
    assert eer(Y, np.zeros(8)) == 0.5


@pytest.mark.parametrize("ties", [False, True])
def test_matches_sklearn(ties):
    y, s = toy(ties=ties)
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert eer(y, s) == pytest.approx(sklearn_eer(y, s), abs=1e-12)


def test_integer_weights_equal_repeated_rows():
    y, s = toy(n=200, ties=True)
    w = np.random.default_rng(3).integers(0, 4, len(y))
    rep = np.repeat(np.arange(len(y)), w)
    assert auc(y, s, w) == pytest.approx(auc(y[rep], s[rep]), abs=1e-12)
    assert eer(y, s, w) == pytest.approx(eer(y[rep], s[rep]), abs=1e-12)
    assert accuracy(y, s, 0.4, w) == pytest.approx(accuracy(y[rep], s[rep], 0.4), abs=1e-12)
    assert auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)


def test_batch_matches_one_by_one():
    y, s = toy(n=300, ties=True)
    w = np.random.default_rng(4).integers(0, 3, (5, len(y))).astype(float)
    out = batch_metrics(y, s, w, threshold=0.3)
    assert set(out) == {"auc", "eer", "acc"}
    for b in range(5):
        assert out["auc"][b] == pytest.approx(auc(y, s, w[b]), abs=1e-12)
        assert out["eer"][b] == pytest.approx(eer(y, s, w[b]), abs=1e-12)
        assert out["acc"][b] == pytest.approx(accuracy(y, s, 0.3, w[b]), abs=1e-12)


def test_one_class_resample_is_nan():
    w = np.r_[np.ones(4), np.zeros(4)][None]
    out = batch_metrics(Y, S, w, threshold=3.0)
    assert np.isnan(out["auc"][0])
    assert np.isnan(out["eer"][0])
    assert out["acc"][0] == pytest.approx(0.5)


def test_youden_threshold_maximises_tpr_minus_fpr():
    y, s = toy(n=400)
    t = youden_threshold(y, s)
    pred = s >= t
    j = pred[y == 1].mean() - pred[y == 0].mean()
    fpr, tpr, _ = roc_curve(y, s)
    assert j == pytest.approx((tpr - fpr).max(), abs=1e-12)


@pytest.mark.parametrize(
    ("y", "s", "match"),
    [
        (np.array([0, 1]), np.array([0.1]), "length"),
        (np.array([0, 2]), np.array([0.1, 0.2]), "0/1"),
        (np.array([1, 1]), np.array([0.1, 0.2]), "both classes"),
        (np.array([0, 1]), np.array([0.1, np.nan]), "finite"),
    ],
)
def test_bad_input(y, s, match):
    with pytest.raises(ValueError, match=match):
        auc(y, s)


def test_class_rates_at_threshold():
    from spectrum.eval.metrics import class_rates

    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.6, 0.7, 0.2, 0.9, 0.3])
    r = class_rates(y, s, 0.5)
    assert r["tpr"] == pytest.approx(0.5)
    assert r["tnr"] == pytest.approx(0.5)
    assert class_rates(y, s, 0.6)["tnr"] == pytest.approx(0.5)
    assert class_rates(y, s, 0.61)["tnr"] == pytest.approx(0.75)
