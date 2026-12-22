"""Ablation 2: Tabular ML baselines (LogisticRegression and HistGradientBoosting)."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from payshield.config import ARTIFACTS_DIR, FEATURE_LABELS, NUMERIC_FEATURES, SEED


@dataclass
class TabularArtifacts:
    logreg: Pipeline
    hgb: HistGradientBoostingClassifier
    feature_names: list[str]
    feature_means: np.ndarray
    feature_stds: np.ndarray


def train_tabular_models(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    feature_cols: list[str] | None = None,
    seed: int = SEED,
) -> TabularArtifacts:
    cols = feature_cols or list(NUMERIC_FEATURES)
    X_train = df.loc[train_mask, cols].to_numpy(dtype=np.float32)
    y_train = df.loc[train_mask, "is_fraud"].to_numpy(dtype=np.int64)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=600, class_weight="balanced", random_state=seed)),
        ]
    )
    logreg.fit(X_train, y_train)

    # Cost-sensitive weighting instead of naive pre-split SMOTE
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    pos_weight = float(np.clip(neg_count / pos_count, 1.0, 12.0))
    sample_weight = np.where(y_train == 1, pos_weight, 1.0).astype(np.float32)

    hgb = HistGradientBoostingClassifier(
        max_depth=6,
        max_iter=220,
        learning_rate=0.06,
        min_samples_leaf=24,
        l2_regularization=1.5,
        random_state=seed,
    )
    hgb.fit(X_train, y_train, sample_weight=sample_weight)

    means = X_train.mean(axis=0)
    stds = np.where(X_train.std(axis=0) > 1e-6, X_train.std(axis=0), 1.0)

    return TabularArtifacts(
        logreg=logreg,
        hgb=hgb,
        feature_names=cols,
        feature_means=means,
        feature_stds=stds,
    )


def predict_tabular(artifacts: TabularArtifacts, df: pd.DataFrame, model_kind: str = "hgb") -> np.ndarray:
    X = df[artifacts.feature_names].to_numpy(dtype=np.float32)
    if model_kind == "logreg":
        return artifacts.logreg.predict_proba(X)[:, 1].astype(np.float32)
    return artifacts.hgb.predict_proba(X)[:, 1].astype(np.float32)


def explain_tabular_row(artifacts: TabularArtifacts, row: pd.Series, top_k: int = 5) -> list[dict]:
    """Compute human-readable reason codes combining linear log-odds contributions and z-score spikes."""
    x = np.array([float(row[c]) for c in artifacts.feature_names], dtype=np.float32)
    scaler: StandardScaler = artifacts.logreg.named_steps["scaler"]
    clf: LogisticRegression = artifacts.logreg.named_steps["clf"]

    z = (x - scaler.mean_) / np.where(scaler.scale_ > 1e-6, scaler.scale_, 1.0)
    contrib = z * clf.coef_[0]

    order = np.argsort(contrib)[::-1]
    reasons: list[dict] = []
    for idx in order:
        if contrib[idx] <= 0.08:
            continue
        feat = artifacts.feature_names[idx]
        reasons.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": round(float(x[idx]), 3),
                "impact": round(float(contrib[idx]), 3),
            }
        )
        if len(reasons) >= top_k:
            break
    return reasons


def save_tabular_artifacts(artifacts: TabularArtifacts, path=None) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    target = path or (ARTIFACTS_DIR / "tabular_models.joblib")
    joblib.dump(artifacts, target)


def load_tabular_artifacts(path=None) -> TabularArtifacts:
    target = path or (ARTIFACTS_DIR / "tabular_models.joblib")
    return joblib.load(target)
