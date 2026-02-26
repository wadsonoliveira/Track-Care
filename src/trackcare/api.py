from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import FeatureConfig, build_feature_table, categorical_columns
from .modeling import load_bundle


class TelemetryRecord(BaseModel):
    timestamp: str
    patient_id: str
    imei: str
    employee_id: str
    sensor_latlong: Optional[str] = None
    sensor_room: str
    rssi: float


class InferenceRequest(BaseModel):
    telemetry: List[TelemetryRecord] = Field(..., min_length=1)
    window_seconds: int = 60
    return_debug: bool = False
    smoothing_window: int = 5


def create_app() -> FastAPI:
    app = FastAPI(title="Track&Care Indoor Localization API", version="1.1.0")

    model_path = os.getenv("MODEL_PATH", "models/model.joblib")
    bundle: Optional[Dict[str, Any]] = None

    try:
        bundle = load_bundle(model_path)
    except Exception:
        bundle = None

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": bundle is not None,
            "model_path": model_path,
        }

    @app.post("/predict")
    def predict(req: InferenceRequest) -> Dict[str, Any]:
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Modelo não encontrado. Defina MODEL_PATH ou gere models/model.joblib com scripts/train.py",
            )

        rows = [r.model_dump() for r in req.telemetry]
        df = pd.DataFrame(rows)

        cfg = FeatureConfig(window=f"{req.window_seconds}s")
        feat, _ = build_feature_table(
            df,
            cfg=cfg,
            known_sensor_rooms=bundle.get("known_sensor_rooms") or [],
        )

        feature_cols = bundle["feature_cols"]
        cat_cols = bundle.get("cat_cols") or categorical_columns()
        classes = np.array(bundle["classes"])

        # Ensure schema consistency
        for c in feature_cols:
            if c not in feat.columns:
                feat[c] = 0.0 if c not in cat_cols else "UNKNOWN"

        X = feat[feature_cols].copy()
        for c in cat_cols:
            X[c] = X[c].astype(str).astype("category")

        model = bundle["model"]
        proba = model.predict_proba(X)
        pred_idx = np.argmax(proba, axis=1)
        pred = classes[pred_idx]
        conf = proba.max(axis=1)

        feat_out = feat[["timestamp", "patient_id"]].copy()
        feat_out["pred_room_raw"] = pred
        feat_out["pred_confidence"] = conf

        # Per patient: last event in the request
        result: List[Dict[str, Any]] = []
        for pid, g in feat_out.groupby("patient_id", sort=False):
            last = g.sort_values("timestamp").iloc[-1]
            result.append({
                "patient_id": str(pid),
                "predicted_room": str(last["pred_room_raw"]),
                "confidence": float(last["pred_confidence"]),
                "timestamp_reference": str(last["timestamp"]),
            })

        # Optional smoothing inside the request batch
        if req.smoothing_window and req.smoothing_window > 1:
            for item in result:
                pid = item["patient_id"]
                gp = feat_out.query("patient_id == @pid").sort_values("timestamp")
                vals = gp["pred_room_raw"].tolist()[-req.smoothing_window:]
                cfs = gp["pred_confidence"].tolist()[-req.smoothing_window:]
                scores: Dict[str, float] = {}
                for i, (v, cf) in enumerate(zip(vals, cfs)):
                    scores[str(v)] = scores.get(str(v), 0.0) + float(cf) * (1.0 + 0.15 * i)
                item["predicted_room_smoothed"] = max(scores.items(), key=lambda kv: kv[1])[0] if scores else item["predicted_room"]

        payload: Dict[str, Any] = {"predictions": result}
        if req.return_debug:
            payload["debug_last_rows"] = feat.tail(5).to_dict(orient="records")
        return payload

    return app


app = create_app()
