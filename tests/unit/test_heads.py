import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from spectrum.eval.heads import HEADS, Grid, fit_head, score, standardise
from spectrum.eval.metrics import auc, youden_threshold

GRID = Grid(lr_C=(1e-3, 1e-1, 10.0), mlp_hidden=(8, 16), mlp_alpha=(1e-4, 1e-1))


def toy(n=600, d=6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(0, 1, (n, d))
    x[:, 0] += 1.2 * y
    x[:, 1] += 0.6 * y * x[:, 2]
    return x.astype(np.float32), y


def splits(seed=0):
    x, y = toy(seed=seed)
    return x[:400], y[:400], x[400:], y[400:]


def test_heads_registry():
    assert HEADS == ("lr", "mlp")


def test_lr_picks_c_by_validation_auc():
    xt, yt, xv, yv = splits()
    fit = fit_head("lr", xt, yt, xv, yv, GRID, seed=0)
    by_c = {
        c: auc(yv, LogisticRegression(C=c, max_iter=5000).fit(xt, yt).decision_function(xv))
        for c in GRID.lr_C
    }
    assert fit.params == {"C": max(by_c, key=lambda c: by_c[c])}
    assert fit.val_auc == pytest.approx(max(by_c.values()))
    assert fit.grid == pytest.approx({f"C={c:g}": v for c, v in by_c.items()})


def test_mlp_picks_by_validation_auc_and_is_seeded():
    xt, yt, xv, yv = splits()
    a = fit_head("mlp", xt, yt, xv, yv, GRID, seed=0)
    b = fit_head("mlp", xt, yt, xv, yv, GRID, seed=0)
    c = fit_head("mlp", xt, yt, xv, yv, GRID, seed=1)
    assert set(a.params) == {"hidden", "alpha"}
    assert a.val_auc == pytest.approx(max(a.grid.values()))
    assert len(a.grid) == 4
    np.testing.assert_array_equal(score(a, xv), score(b, xv))
    assert not np.array_equal(score(a, xv), score(c, xv))


@pytest.mark.parametrize("head", HEADS)
def test_threshold_is_youden_on_validation_scores(head):
    xt, yt, xv, yv = splits()
    fit = fit_head(head, xt, yt, xv, yv, GRID, seed=0)
    s = score(fit, xv)
    assert s.shape == (len(yv),)
    assert np.isfinite(s).all()
    assert fit.threshold == youden_threshold(yv, s)
    assert auc(yv, s) == pytest.approx(fit.val_auc)


def test_ties_keep_the_first_grid_entry():
    xt, yt, xv, yv = splits()
    flat = Grid(lr_C=(1.0, 1.0 + 1e-12), mlp_hidden=(8,), mlp_alpha=(1e-4,))
    assert fit_head("lr", xt, yt, xv, yv, flat, seed=0).params == {"C": 1.0}


def test_unknown_head():
    xt, yt, xv, yv = splits()
    with pytest.raises(ValueError, match="head"):
        fit_head("svm", xt, yt, xv, yv, GRID, seed=0)


def test_standardise_fits_on_train_only_and_keeps_constant_columns_at_zero():
    rng = np.random.default_rng(0)
    train = rng.normal(5, 2, (100, 3)).astype(np.float32)
    train[:, 1] = 7.0
    other = rng.normal(5, 2, (20, 3)).astype(np.float32)
    other[:, 1] = 7.0
    zt, zo = standardise(train, other)
    np.testing.assert_allclose(zt.mean(axis=0), [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(zt[:, [0, 2]].std(axis=0), 1, atol=1e-6)
    assert (zt[:, 1] == 0).all()
    assert (zo[:, 1] == 0).all()
    np.testing.assert_allclose(
        zo[:, 0], (other[:, 0] - train[:, 0].mean()) / train[:, 0].std(), rtol=1e-5
    )
    assert zt.dtype == np.float64


def test_standardising_a_concatenation_equals_per_block():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 3, (50, 4)), rng.normal(10, 0.1, (50, 2))
    a2, b2 = rng.normal(0, 3, (9, 4)), rng.normal(10, 0.1, (9, 2))
    joint = standardise(np.hstack([a, b]), np.hstack([a2, b2]))
    za, za2 = standardise(a, a2)
    zb, zb2 = standardise(b, b2)
    np.testing.assert_allclose(joint[0], np.hstack([za, zb]))
    np.testing.assert_allclose(joint[1], np.hstack([za2, zb2]))
