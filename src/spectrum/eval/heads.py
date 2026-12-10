import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spectrum.eval.metrics import auc, youden_threshold

HEADS = ("lr", "mlp")


@dataclass(frozen=True)
class Grid:
    lr_C: tuple[float, ...]
    mlp_hidden: tuple[int, ...]
    mlp_alpha: tuple[float, ...]


@dataclass(frozen=True)
class Fit:
    head: str
    params: dict[str, Any]
    val_auc: float
    threshold: float
    grid: dict[str, float] = field(repr=False)
    model: Any = field(repr=False)
    n_iter: int = 0


def standardisation(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # As sklearn's StandardScaler: zero-variance columns get scale 1, so a column that is constant
    # everywhere (r32 DCT's single-block scale) stays exactly 0 on every split.
    x = np.asarray(train, dtype=np.float64)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return x.mean(axis=0), scale


def standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mean, scale = standardisation(train)
    return [(np.asarray(a, dtype=np.float64) - mean) / scale for a in (train, *others)]


def _candidates(head: str, grid: Grid, seed: int) -> list[tuple[str, dict[str, Any], Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    if head == "lr":
        return [(f"C={c:g}", {"C": c}, LogisticRegression(C=c, max_iter=5000)) for c in grid.lr_C]
    if head == "mlp":
        return [
            (
                f"hidden={h},alpha={a:g}",
                {"hidden": h, "alpha": a},
                MLPClassifier(
                    hidden_layer_sizes=(h,),
                    alpha=a,
                    early_stopping=True,
                    max_iter=200,
                    random_state=seed,
                ),
            )
            for h in grid.mlp_hidden
            for a in grid.mlp_alpha
        ]
    raise ValueError(f"unknown head {head!r}; choose from {', '.join(HEADS)}")


def _raw_score(head: str, model: Any, z: np.ndarray) -> np.ndarray:
    if head == "lr":
        return model.decision_function(z)
    return model.predict_proba(z)[:, 1]


def fit_head(
    head: str,
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    grid: Grid,
    seed: int,
) -> Fit:
    """Fit every grid candidate on train, keep the best val AUC (first on ties)."""
    from sklearn.exceptions import ConvergenceWarning

    best: tuple[float, str, dict[str, Any], Any] | None = None
    scores: dict[str, float] = {}
    for name, params, model in _candidates(head, grid, seed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(z_train, y_train)
        scores[name] = auc(y_val, _raw_score(head, model, z_val))
        if best is None or scores[name] > best[0]:
            best = (scores[name], name, params, model)
    assert best is not None
    val_auc, _, params, model = best
    n_iter = int(np.max(model.n_iter_))
    return Fit(
        head=head,
        params=params,
        val_auc=val_auc,
        threshold=youden_threshold(y_val, _raw_score(head, model, z_val)),
        grid=scores,
        model=model,
        n_iter=n_iter,
    )


def score(fit: Fit, z: np.ndarray) -> np.ndarray:
    return np.asarray(_raw_score(fit.head, fit.model, z), dtype=np.float64)
