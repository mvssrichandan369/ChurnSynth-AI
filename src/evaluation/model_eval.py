"""Baseline churn models trained on the synthetic ML table.

Models: Logistic Regression, Random Forest, XGBoost (falls back to sklearn's
HistGradientBoosting when xgboost is not installed).  Class imbalance is handled with
class weights; we report threshold-based metrics at 0.5 plus threshold-free ROC-AUC / PR-AUC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.generator.features import ID_COLS, LABEL

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False


def _split(df: pd.DataFrame, split: str, seed: int, test_size: float):
    if split == "time":       # train on earlier cutoffs, test on later ones
        order = df["cutoff_month"].rank(method="first")
        cut = order.quantile(1 - test_size)
        return df[order <= cut], df[order > cut]
    return train_test_split(df, test_size=test_size, stratify=df[LABEL], random_state=seed)


def _make_model(name: str, seed: int, pos_weight: float):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "rf":
        return RandomForestClassifier(n_estimators=250, min_samples_leaf=5, n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    if name == "xgb":
        if HAS_XGB:
            return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                 eval_metric="logloss", random_state=seed, n_jobs=2)
        return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06,
                                              class_weight="balanced", random_state=seed)
    raise ValueError(name)


def metrics_at_threshold(y_true, scores: dict, threshold: float = 0.5) -> pd.DataFrame:
    """Threshold-dependent metrics for already-computed probabilities (no retraining).

    `scores` = {model_label: predicted_probability_array}. ROC-AUC / PR-AUC do not depend on
    the threshold; accuracy / precision / recall / F1 do.
    """
    rows = []
    for label, proba in scores.items():
        pred = (np.asarray(proba) >= threshold).astype(int)
        rows.append({"model": label, "accuracy": accuracy_score(y_true, pred),
                     "precision": precision_score(y_true, pred, zero_division=0),
                     "recall": recall_score(y_true, pred, zero_division=0),
                     "f1": f1_score(y_true, pred, zero_division=0),
                     "roc_auc": roc_auc_score(y_true, proba),
                     "pr_auc": average_precision_score(y_true, proba)})
    return pd.DataFrame(rows).round(4)


def train_and_evaluate(flat: pd.DataFrame, models=("logreg", "rf", "xgb"), split: str = "stratified",
                       seed: int = 42, test_size: float = 0.25, drop_cols=(), threshold: float = 0.5) -> dict:
    """Returns {'metrics': DataFrame, 'roc': {model: (fpr, tpr)}, 'importance': {...}, ...}.

    Also returns 'y_test' and 'scores' ({model: probabilities}) so a UI can re-threshold live.
    """
    drop = set(ID_COLS) | {LABEL} | set(drop_cols)
    feats = [c for c in flat.columns if c not in drop]
    train, test = _split(flat, split, seed, test_size)
    Xtr, ytr, Xte, yte = train[feats], train[LABEL], test[feats], test[LABEL]
    cat = Xtr.select_dtypes(exclude="number").columns.tolist()
    num = [c for c in feats if c not in cat]
    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

    metrics, roc, importance, scores = [], {}, {}, {}
    for name in models:
        scaler = StandardScaler() if name == "logreg" else "passthrough"
        pre = ColumnTransformer([("num", scaler, num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
        pipe = Pipeline([("pre", pre), ("model", _make_model(name, seed, pos_weight))])
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = (proba >= threshold).astype(int)
        label = {"logreg": "Logistic Regression", "rf": "Random Forest",
                 "xgb": "XGBoost" if HAS_XGB else "HistGradientBoosting (XGB fallback)"}[name]
        metrics.append({"model": label, "accuracy": accuracy_score(yte, pred),
                        "precision": precision_score(yte, pred, zero_division=0),
                        "recall": recall_score(yte, pred, zero_division=0),
                        "f1": f1_score(yte, pred, zero_division=0),
                        "roc_auc": roc_auc_score(yte, proba),
                        "pr_auc": average_precision_score(yte, proba)})
        fpr, tpr, _ = roc_curve(yte, proba)
        roc[label] = (fpr, tpr)
        scores[label] = proba
        names = pipe.named_steps["pre"].get_feature_names_out()
        mdl = pipe.named_steps["model"]
        if hasattr(mdl, "feature_importances_"):
            importance[label] = pd.Series(mdl.feature_importances_, index=names).sort_values(ascending=False)
        elif hasattr(mdl, "coef_"):
            importance[label] = pd.Series(np.abs(mdl.coef_[0]), index=names).sort_values(ascending=False)
    out = pd.DataFrame(metrics).round(4)
    return {"metrics": out, "roc": roc, "importance": importance,
            "n_train": len(train), "n_test": len(test), "test_pos_rate": float(yte.mean()),
            "split": split, "features": feats, "y_test": yte.to_numpy(), "scores": scores,
            "train_pos_rate": float(ytr.mean())}
