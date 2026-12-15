"""Model zoo.

Supervised models are binary (benign/legitimate = 0, malicious/fraud = 1) and cost-sensitive,
because positives are rare (class weights / scale_pos_weight instead of resampling, so that the
score distribution of benign traffic, which sets the alert threshold, is not distorted).
Novelty detectors (Isolation Forest, autoencoder) are fitted on benign rows only, so their training
data are identical whichever attack family is held out."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SUPERVISED = ["logreg", "random_forest", "xgboost", "lightgbm"]
NOVELTY = ["isolation_forest", "autoencoder"]

# small grids, tuned by inner leave-family-out (IDS) or on the validation month (BAF)
GRIDS = {
    "logreg": [{"C": 0.1}, {"C": 1.0}],
    "random_forest": [{"min_samples_leaf": 1}, {"min_samples_leaf": 5}],
    "xgboost": [{"max_depth": 4}, {"max_depth": 8}],
    "lightgbm": [{"num_leaves": 31}, {"num_leaves": 127}],
    "isolation_forest": [{"max_samples": 256}, {"max_samples": 1024}],
    "autoencoder": [{"alpha": 1e-4}, {"alpha": 1e-3}],
}


def signed_log(X: np.ndarray) -> np.ndarray:
    """Compress heavy-tailed flow counters before scaling (used by LR and the autoencoder)."""
    return np.sign(X) * np.log1p(np.abs(X))


class _LogScaled:
    """Wraps an estimator with signed-log + standard scaling (fitted on its own training data)."""

    def __init__(self, est):
        self.pipe = make_pipeline(StandardScaler(), est)

    def fit(self, X, y=None, **kw):
        self.pipe.fit(signed_log(np.asarray(X, dtype=float)), y, **kw)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(signed_log(np.asarray(X, dtype=float)))


class Autoencoder:
    """Undercomplete MLP autoencoder; anomaly score = mean squared reconstruction error."""

    def __init__(self, alpha=1e-4, seed=0, fast=False):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=(64, 16, 64), alpha=alpha, max_iter=30 if fast else 80,
                                early_stopping=True, random_state=seed, batch_size=512)

    def fit(self, X):
        Z = self.scaler.fit_transform(signed_log(np.asarray(X, dtype=float)))
        Z = np.clip(Z, -10, 10)
        n = min(len(Z), 200_000)
        idx = np.random.default_rng(0).choice(len(Z), n, replace=False)
        self.net.fit(Z[idx], Z[idx])
        return self

    def score(self, X):
        Z = np.clip(self.scaler.transform(signed_log(np.asarray(X, dtype=float))), -10, 10)
        return np.mean((self.net.predict(Z) - Z) ** 2, axis=1)


def make_model(name: str, params: dict, n_pos: int, n_neg: int, seed: int, fast: bool = False):
    spw = max(n_neg / max(n_pos, 1), 1.0)
    n_trees = 100 if fast else 300
    if name == "logreg":
        return _LogScaled(LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed, **params))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=n_trees, class_weight="balanced_subsample", max_samples=0.3,
                                      n_jobs=-1, random_state=seed, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n_trees, learning_rate=0.1, tree_method="hist", scale_pos_weight=spw,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed,
                             eval_metric="aucpr", **params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n_trees, learning_rate=0.05, scale_pos_weight=spw, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, **params)
    if name == "isolation_forest":
        return IsolationForest(n_estimators=n_trees, random_state=seed, n_jobs=-1, **params)
    if name == "autoencoder":
        return Autoencoder(seed=seed, fast=fast, **params)
    raise ValueError(name)


def fit_score(name, params, X_train, y_train, seed, fast=False):
    """Fit `name` and return a scoring function (higher = more suspicious).
    Novelty detectors only ever see rows with y == 0."""
    if name in NOVELTY:
        Xb = X_train[np.asarray(y_train) == 0]
        m = make_model(name, params, 1, len(Xb), seed, fast).fit(Xb)
        if name == "isolation_forest":
            return m, (lambda X: -m.score_samples(X))
        return m, m.score
    y = np.asarray(y_train)
    m = make_model(name, params, int(y.sum()), int((1 - y).sum()), seed, fast).fit(X_train, y)
    return m, (lambda X: m.predict_proba(X)[:, 1])


def encode(df: pd.DataFrame, cat_cols: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot encode categoricals; align to `columns` (the training layout) when given."""
    X = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.astype(float)
