"""Shared utilities: metrics at a fixed false-positive budget, bootstrap CIs, PSI,
SHAP attribution rankings and their stability. Used by every experiment script."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | None = None) -> dict:
    with open(path or ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def out_dir(cfg: dict, *parts: str) -> Path:
    p = ROOT / cfg["paths"]["results"] / Path(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


# ----------------------------------------------------------------------------
# Thresholds and metrics
# ----------------------------------------------------------------------------
def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    """Alert threshold tau such that a fraction `fpr` of *validation benign* scores exceed it.
    Fixing tau on benign validation data (never on test data) keeps the false-positive
    budget honest when the attack population at test time is unseen."""
    return float(np.quantile(np.asarray(benign_scores), 1.0 - fpr))


def recall_at_threshold(y: np.ndarray, s: np.ndarray, tau: float) -> float:
    pos = y == 1
    return float(np.mean(s[pos] > tau)) if pos.any() else float("nan")


def fpr_at_threshold(y: np.ndarray, s: np.ndarray, tau: float) -> float:
    neg = y == 0
    return float(np.mean(s[neg] > tau)) if neg.any() else float("nan")


def metric_block(y: np.ndarray, s: np.ndarray, taus: dict[str, float]) -> dict:
    """All metrics for one (model, fold). `taus` maps a label like 'fpr1' to a threshold."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    out = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    both = 0 < y.sum() < len(y)
    out["auroc"] = float(roc_auc_score(y, s)) if both else float("nan")
    out["pr_auc"] = float(average_precision_score(y, s)) if both else float("nan")
    for name, tau in taus.items():
        pred = (s > tau).astype(int)
        out[f"recall_{name}"] = recall_at_threshold(y, s, tau)
        out[f"realized_fpr_{name}"] = fpr_at_threshold(y, s, tau)
        out[f"mcc_{name}"] = float(matthews_corrcoef(y, pred)) if both else float("nan")
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        out[f"precision_{name}"] = tp / (tp + fp) if (tp + fp) else float("nan")
        out[f"alerts_{name}"] = tp + fp
    return out


def bootstrap_ci(y, s, tau, stat="recall", n_boot=500, seed=0, alpha=0.05):
    """Percentile CI for recall (resampling positives) or AUROC (stratified resampling)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        bp = rng.choice(pos, len(pos), replace=True)
        if stat == "recall":
            vals.append(np.mean(s[bp] > tau))
        else:
            bn = rng.choice(neg, len(neg), replace=True)
            idx = np.concatenate([bp, bn])
            vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------
# Label-free drift signals
# ----------------------------------------------------------------------------
def psi_feature(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of one feature, quantile bins taken from the reference."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref[~np.isnan(ref)], np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant or low-cardinality feature: use its values as categories
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([np.mean(ref == c) for c in cats]) + eps
        c = np.array([np.mean(cur == v) for v in cats]) + eps
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref) + eps
        c = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def psi_frame(ref: pd.DataFrame, cur: pd.DataFrame, bins: int = 10) -> float:
    """Mean PSI across features (a simple, label-free covariate-shift monitor)."""
    return float(np.mean([psi_feature(ref[c].values, cur[c].values, bins) for c in ref.columns]))


def mean_abs_shap(explainer, X: pd.DataFrame, max_rows: int = 2000, seed: int = 0) -> np.ndarray:
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):  # older shap returns [class0, class1]
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., -1]
    return np.abs(sv).mean(axis=0)


def rank_rho(a: np.ndarray, b: np.ndarray) -> float:
    rho = spearmanr(a, b).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def rho_noise_floor(explainer, X_ref: pd.DataFrame, ref_importance: np.ndarray, window: int,
                    n_boot: int = 30, q: float = 0.05, seed: int = 0) -> float:
    """Lower q-quantile of rho between the reference ranking and same-size bootstrap windows
    drawn from the *reference* distribution. A test window whose rho falls below this value has
    shifted more than sampling noise alone would explain."""
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_boot):
        idx = rng.choice(len(X_ref), min(window, len(X_ref)), replace=True)
        imp = mean_abs_shap(explainer, X_ref.iloc[idx], max_rows=window, seed=seed)
        rhos.append(rank_rho(ref_importance, imp))
    return float(np.quantile(rhos, q))


def psi_noise_ceiling(X_ref: pd.DataFrame, window: int, n_boot: int = 30, q: float = 0.95,
                      seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(len(X_ref), min(window, len(X_ref)), replace=True)
        vals.append(psi_frame(X_ref, X_ref.iloc[idx]))
    return float(np.quantile(vals, q))
