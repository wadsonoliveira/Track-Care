from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from .features import FeatureConfig, build_feature_table, categorical_columns, default_feature_columns


def train_model(
    df: pd.DataFrame,
    cfg: FeatureConfig,
    random_state: int = 42,
) -> Tuple[Dict, pd.DataFrame]:
    """Train the core model (no patient_id; no imei as categorical ID)."""
    feat, rooms = build_feature_table(df, cfg=cfg, known_sensor_rooms=None)

    target = feat["actual_patient_room"].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(target.values)

    feature_cols = default_feature_columns(rooms)
    cat_cols = categorical_columns()

    # Ensure all expected columns exist
    for c in feature_cols:
        if c not in feat.columns:
            feat[c] = 0.0 if c not in cat_cols else "UNKNOWN"

    X = feat[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str).astype("category")

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(le.classes_),
        n_estimators=90,
        learning_rate=0.06,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y, categorical_feature=cat_cols)

    bundle = {
        "model": model,
        "classes": le.classes_.tolist(),
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "known_sensor_rooms": rooms,
        "feature_config": asdict(cfg),
    }
    return bundle, feat


def _smooth_by_patient(
    timestamps: pd.Series,
    patient_ids: pd.Series,
    pred_labels: np.ndarray,
    confidences: np.ndarray,
    window_size: int = 5,
) -> np.ndarray:
    aux = pd.DataFrame({
        "row_id": np.arange(len(pred_labels)),
        "timestamp": pd.to_datetime(timestamps),
        "patient_id": patient_ids.astype(str),
        "pred": pred_labels,
        "conf": confidences,
    }).sort_values(["patient_id", "timestamp", "row_id"])

    smoothed = np.empty(len(aux), dtype=object)

    for _, g in aux.groupby("patient_id", sort=False):
        preds = g["pred"].tolist()
        confs = g["conf"].tolist()
        out = []
        for t in range(len(g)):
            start = max(0, t - (window_size - 1))
            scores = {}
            local_len = t - start + 1
            for j, k in enumerate(range(start, t + 1)):
                label = preds[k]
                weight = float(confs[k]) * (1.0 + 0.15 * j / max(local_len, 1))
                scores[label] = scores.get(label, 0.0) + weight
            out.append(max(scores.items(), key=lambda kv: kv[1])[0])
        smoothed[g.index.values] = np.array(out, dtype=object)

    return pd.Series(smoothed, index=aux["row_id"].values).sort_index().values


def evaluate_leave_one_imei_out(
    df: pd.DataFrame,
    cfg: FeatureConfig,
    random_state: int = 42,
) -> Dict:
    """Offline evaluation that simulates unseen devices (IMEI holdout)."""
    feat, rooms = build_feature_table(df, cfg=cfg, known_sensor_rooms=None)

    target_text = feat["actual_patient_room"].astype(str)
    le = LabelEncoder()
    y = le.fit_transform(target_text.values)

    feature_cols = default_feature_columns(rooms)
    cat_cols = categorical_columns()
    for c in feature_cols:
        if c not in feat.columns:
            feat[c] = 0.0 if c not in cat_cols else "UNKNOWN"

    groups = feat["imei"].astype(str).values
    logo = LeaveOneGroupOut()

    oof_pred = np.empty(len(feat), dtype=int)
    oof_conf = np.empty(len(feat), dtype=float)

    fold_metrics: List[Dict] = []

    for train_idx, test_idx in logo.split(feat, y, groups=groups):
        X_train = feat.iloc[train_idx][feature_cols].copy()
        X_test = feat.iloc[test_idx][feature_cols].copy()

        # Align categorical domains between train/test
        for c in cat_cols:
            train_vals = X_train[c].astype(str)
            test_vals = X_test[c].astype(str)
            categories = sorted(set(train_vals.unique()).union(set(test_vals.unique())))
            X_train[c] = pd.Categorical(train_vals, categories=categories)
            X_test[c] = pd.Categorical(test_vals, categories=categories)

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(le.classes_),
            n_estimators=90,
            learning_rate=0.06,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y[train_idx], categorical_feature=cat_cols)

        proba = model.predict_proba(X_test)
        pred_idx = np.argmax(proba, axis=1)
        conf = np.max(proba, axis=1)

        oof_pred[test_idx] = pred_idx
        oof_conf[test_idx] = conf

        holdout_imei = str(feat.iloc[test_idx]["imei"].iloc[0])
        fold_metrics.append({
            "holdout_imei": holdout_imei,
            "n_rows": int(len(test_idx)),
            "accuracy_raw": float(accuracy_score(y[test_idx], pred_idx)),
            "f1_macro_raw": float(f1_score(y[test_idx], pred_idx, average="macro")),
        })

    pred_labels_raw = le.inverse_transform(oof_pred)
    pred_labels_smooth5 = _smooth_by_patient(
        timestamps=feat["timestamp"],
        patient_ids=feat["patient_id"],
        pred_labels=pred_labels_raw,
        confidences=oof_conf,
        window_size=5,
    )

    metrics = {
        "window": cfg.window,
        "validation_strategy": "LeaveOneGroupOut by imei (unseen device simulation)",
        "core_model": {
            "algorithm": "LightGBM multiclass",
            "features": "rolling stats + sensor-room proportions + current sensor/employee + causal device calibration",
            "overall_accuracy_raw": float(accuracy_score(target_text, pred_labels_raw)),
            "overall_f1_macro_raw": float(f1_score(target_text, pred_labels_raw, average="macro")),
            "overall_accuracy_smooth5": float(accuracy_score(target_text, pred_labels_smooth5)),
            "overall_f1_macro_smooth5": float(f1_score(target_text, pred_labels_smooth5, average="macro")),
            "fold_metrics": sorted(fold_metrics, key=lambda d: d["holdout_imei"]),
        },
    }

    return metrics


def save_bundle(bundle: Dict, path: str) -> None:
    joblib.dump(bundle, path)


def load_bundle(path: str) -> Dict:
    return joblib.load(path)
