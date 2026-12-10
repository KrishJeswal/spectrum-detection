import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from typer.testing import CliRunner

from spectrum.cli import app
from spectrum.features.extract import extract_dct
from spectrum.scorer import C_GRID, load_scorer, predict_proba, train_condition, train_dct_scorers


def data(n: int, d: int, seed: int, shift: float = 1.0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    x = rng.standard_normal((n, d)).astype(np.float32)
    x[:, 0] += shift * y
    return x, y


@pytest.fixture(scope="module")
def trained():
    (xt, yt), (xv, yv), (xs, ys) = data(400, 12, 0), data(200, 12, 1), data(200, 12, 2)
    xt[:, 5] = 3.0
    xv[:, 5] = 3.0
    xs[:, 5] = 3.0
    return train_condition(xt, yt, xv, yv, xs, ys, seed=0), (xt, yt, xv, yv, xs, ys)


def test_numpy_inference_matches_sklearn(trained):
    entry, (xt, yt, *_rest) = trained
    scaler = StandardScaler().fit(xt)
    clf = LogisticRegression(C=entry["C"], max_iter=5000, random_state=0).fit(
        scaler.transform(xt), yt
    )
    probe = data(50, 12, 9)[0]
    expected = clf.predict_proba(scaler.transform(probe))[:, 1]
    np.testing.assert_allclose(
        [predict_proba(entry, row) for row in probe], expected, rtol=1e-6, atol=1e-6
    )


def test_c_is_chosen_by_validation_auc(trained):
    entry, (xt, yt, xv, yv, _, _) = trained
    scaler = StandardScaler().fit(xt)
    aucs = {
        c: roc_auc_score(
            yv,
            LogisticRegression(C=c, max_iter=5000, random_state=0)
            .fit(scaler.transform(xt), yt)
            .decision_function(scaler.transform(xv)),
        )
        for c in C_GRID
    }
    assert entry["C"] in C_GRID
    assert entry["val_auc"] == pytest.approx(max(aucs.values()))


def test_metrics_and_threshold(trained):
    entry, _ = trained
    assert 0.7 < entry["val_auc"] <= 1.0
    assert 0.7 < entry["test_auc"] <= 1.0
    assert 0.0 < entry["threshold"] < 1.0
    assert entry["n_train"] == 400


def test_zero_variance_column_stays_finite(trained):
    entry, _ = trained
    assert entry["scale"][5] == 1.0
    assert np.isfinite(predict_proba(entry, np.full(12, 3.0, dtype=np.float32)))


def test_train_save_load_roundtrip(make_pipeline, tmp_path):
    cfg, df, images, _ = make_pipeline(resolutions=[32], jpeg_qualities=["none", 75])
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    model = train_dct_scorers(cfg.paths.features, images, df, cfg.conditions, seed=0)
    path = tmp_path / "scorer.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    loaded = load_scorer(path)
    assert loaded is not None
    assert set(loaded["conditions"]) == {"r32_qnone", "r32_q75"}
    assert loaded["model"] == "dct-logistic-regression"
    entry = loaded["conditions"]["r32_q75"]
    assert len(entry["coef"]) == len(entry["mean"]) == len(entry["scale"]) == 442
    assert 0.0 <= predict_proba(entry, np.zeros(442, dtype=np.float32)) <= 1.0


def test_load_scorer_missing_returns_none(tmp_path):
    assert load_scorer(tmp_path / "nope.json") is None


def test_cli_trains_and_writes_the_model(make_pipeline):
    cfg, df, images, cfg_path = make_pipeline(resolutions=[32], jpeg_qualities=["none"])
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "demo", "train-dct"])
    assert result.exit_code == 0, result.output
    out = cfg.paths.results / "demo" / "dct_scorer.json"
    assert "r32_qnone" in json.loads(out.read_text(encoding="utf-8"))["conditions"]
    assert "r32_qnone" in result.output


def test_fusion_export_is_the_evaluated_lr_fit(eval_pipeline):
    import polars as pl

    from spectrum.eval.run import grid_of, run_eval
    from spectrum.scorer import predict_logit, train_fusion_scorers

    cfg, df, _ = eval_pipeline
    out, _ = run_eval(cfg, df, feature_sets=["dct+clip"], heads=["lr"], log=lambda _: None)
    images = cfg.paths.processed / "images"
    model = train_fusion_scorers(cfg.paths.features, images, df, cfg.conditions, grid_of(cfg))
    assert model["features"] == "dct+clip"
    for row in out.filter(pl.col("seed") == 0).iter_rows(named=True):
        entry = model["conditions"][row["condition"]]
        assert json.loads(row["params"]) == {"C": entry["C"]}
        assert entry["val_auc"] == row["val_auc"]
        assert entry["threshold_logit"] == row["threshold"]
        assert entry[f"{row['eval_set']}_auc"] == pytest.approx(row["auc"], abs=1e-12)
    entry = next(iter(model["conditions"].values()))
    assert predict_logit(entry, np.asarray(entry["mean"])) == pytest.approx(entry["intercept"])


def test_cli_export_writes_the_fusion_model(eval_pipeline):
    cfg, _, cfg_path = eval_pipeline
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "demo", "export"])
    assert result.exit_code == 0, result.output
    out = json.loads((cfg.paths.results / "demo" / "fusion_scorer.json").read_text("utf-8"))
    assert set(out["conditions"]) == {c.id for c in cfg.conditions}
    assert "xtest AUC" in result.output


def test_cli_export_without_clip_features_explains(make_pipeline):
    cfg, df, images, cfg_path = make_pipeline(resolutions=[32], jpeg_qualities=["none"])
    extract_dct(cfg.paths.features, images, df, cfg.conditions)
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "demo", "export"])
    assert result.exit_code == 2
    assert "demo export failed" in result.output
