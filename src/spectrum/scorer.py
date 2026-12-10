import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from spectrum.config import Condition
from spectrum.data.manifest import id_hash
from spectrum.features.store import load_features

C_GRID = (0.01, 0.1, 1.0, 10.0)
MODEL_NAME = "dct-logistic-regression"
NOTE = (
    "Preliminary DCT-only scorer for the demo: per condition, standardisation fitted on train, "
    "logistic regression with C chosen by val AUC, threshold by val Youden J, test/xtest AUC "
    "from one seed without CIs. Not the phase 04 evaluation."
)


def train_condition(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    z_train, z_val, z_test = (scaler.transform(x) for x in (x_train, x_val, x_test))
    best: tuple[float, float, Any] | None = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=5000, random_state=seed).fit(z_train, y_train)
        auc = float(roc_auc_score(y_val, clf.decision_function(z_val)))
        if best is None or auc > best[0]:
            best = (auc, c, clf)
    assert best is not None
    val_auc, c, clf = best
    fpr, tpr, thresholds = roc_curve(y_val, clf.predict_proba(z_val)[:, 1])
    threshold = float(min(thresholds[int(np.argmax(tpr - fpr))], 1.0))
    return {
        "C": c,
        "mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
        "scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": threshold,
        "val_auc": val_auc,
        "test_auc": float(roc_auc_score(y_test, clf.decision_function(z_test))),
        "n_train": len(y_train),
    }


def train_dct_scorers(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    seed: int,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    split = manifest["split"].to_numpy()
    labels = manifest["label"].to_numpy().astype(np.int64)
    rows = {s: split == s for s in ("train", "val", "test", "xtest")}
    out: dict[str, Any] = {}
    for cond in conditions:
        x = np.asarray(load_features(features_dir, "dct", cond, manifest, images_dir))
        entry = train_condition(
            *(arr for s in ("train", "val", "test") for arr in (x[rows[s]], labels[rows[s]])),
            seed=seed,
        )
        if rows["xtest"].any():
            scores = [predict_logit(entry, r) for r in x[rows["xtest"]]]
            entry["xtest_auc"] = float(roc_auc_score(labels[rows["xtest"]], scores))
        out[cond.id] = entry
    return {
        "model": MODEL_NAME,
        "note": NOTE,
        "seed": seed,
        "manifest_sha256": id_hash(manifest["image_id"]),
        "conditions": out,
    }


def predict_logit(entry: dict[str, Any], features: np.ndarray) -> float:
    z = (np.asarray(features, dtype=np.float64) - np.asarray(entry["mean"])) / np.asarray(
        entry["scale"]
    )
    return float(z @ np.asarray(entry["coef"]) + entry["intercept"])


def predict_proba(entry: dict[str, Any], features: np.ndarray) -> float:
    return float(1.0 / (1.0 + np.exp(-predict_logit(entry, features))))


def load_scorer(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


FUSION_MODEL = "dct+clip-logistic-regression"
FUSION_FEATURES = "dct+clip"
FUSION_NOTE = (
    "Phase 04 model for the demo: per condition, dct (442) + clip (768) features standardised "
    "with train statistics, logistic regression with C chosen by val AUC, threshold by val "
    "Youden J on the decision function (deterministic, so this is the evaluated fit). "
    "Scores are P(fake) = sigmoid(logit)."
)


def _sigmoid(v: float) -> float:
    return float(1.0 / (1.0 + np.exp(-v)))


def train_fusion_scorers(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    grid: Any,
) -> dict[str, Any]:
    from spectrum.eval.heads import fit_head, score, standardisation
    from spectrum.eval.metrics import auc
    from spectrum.eval.run import Split, load_feature_set

    split = Split.of(manifest)
    y, rows = split.labels, split.rows
    out: dict[str, Any] = {}
    for cond in conditions:
        x = load_feature_set(features_dir, images_dir, manifest, cond, FUSION_FEATURES)
        mean, scale = standardisation(x[rows["train"]])
        z = {s: (np.asarray(x[r], dtype=np.float64) - mean) / scale for s, r in rows.items()}
        fit = fit_head("lr", z["train"], y[rows["train"]], z["val"], y[rows["val"]], grid, 0)
        entry: dict[str, Any] = {
            "C": fit.params["C"],
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "coef": fit.model.coef_[0].tolist(),
            "intercept": float(fit.model.intercept_[0]),
            "threshold_logit": fit.threshold,
            "threshold": _sigmoid(fit.threshold),
            "val_auc": fit.val_auc,
            "n_train": len(rows["train"]),
            "test_auc": auc(y[rows["test"]], score(fit, z["test"])),
            "xtest_auc": auc(y[rows["xtest"]], score(fit, z["xtest"])),
        }
        out[cond.id] = entry
    return {
        "model": FUSION_MODEL,
        "features": FUSION_FEATURES,
        "note": FUSION_NOTE,
        "manifest_sha256": id_hash(manifest["image_id"]),
        "conditions": out,
    }
