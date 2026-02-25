from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import joblib
from collections import Counter

app = FastAPI(title="Track&Care Indoor Localization API", version="1.0.0")

bundle = None
try:
    bundle = joblib.load("model.joblib")
except Exception:
    bundle = None

class TelemetryRecord(BaseModel):
    timestamp: str
    patient_id: str
    imei: str
    employee_id: str
    sensor_latlong: Optional[str] = None
    sensor_room: str
    rssi: float

class InferenceRequest(BaseModel):
    telemetry: List[TelemetryRecord]
    window_seconds: int = 60
    return_debug: bool = False

def _parse_latlon(series):
    if series.isna().all():
        return pd.DataFrame({"sensor_lat": np.nan, "sensor_lon": np.nan})
    p = series.fillna("").astype(str).str.split(",", expand=True)
    lat = pd.to_numeric(p[0].str.strip(), errors="coerce")
    lon = pd.to_numeric(p[1].str.strip(), errors="coerce")
    return pd.DataFrame({"sensor_lat": lat, "sensor_lon": lon})

def make_features(df: pd.DataFrame, window: str = "60s") -> pd.DataFrame:
    d=df.copy()
    d["timestamp"]=pd.to_datetime(d["timestamp"])
    if "sensor_lat" not in d.columns or "sensor_lon" not in d.columns:
        ll = _parse_latlon(d.get("sensor_latlong"))
        d["sensor_lat"] = ll["sensor_lat"]
        d["sensor_lon"] = ll["sensor_lon"]
    d=d.sort_values(["patient_id","timestamp"])
    d["rssi_clip"]=d["rssi"].clip(-110,-20)
    d["rssi_bad"]=((d["rssi"]>-20)|(d["rssi"]<-110)).astype(int)
    secs=d["timestamp"].dt.hour*3600+d["timestamp"].dt.minute*60+d["timestamp"].dt.second
    d["tod_sin"]=np.sin(2*np.pi*secs/86400)
    d["tod_cos"]=np.cos(2*np.pi*secs/86400)
    parts=[]
    rooms = sorted(d["sensor_room"].astype(str).unique())
    for pid,g in d.groupby("patient_id", sort=False):
        g=g.sort_values("timestamp").copy().set_index("timestamp")
        rr=g["rssi_clip"].rolling(window,min_periods=1)
        g["w_count"]=rr.count(); g["w_rssi_mean"]=rr.mean(); g["w_rssi_std"]=rr.std().fillna(0)
        g["w_rssi_min"]=rr.min(); g["w_rssi_max"]=rr.max(); g["w_rssi_median"]=rr.median()
        g["w_rssi_q90"]=rr.quantile(0.9); g["w_rssi_q10"]=rr.quantile(0.1); g["w_rssi_range"]=g["w_rssi_max"]-g["w_rssi_min"]
        g["w_outlier_rate"]=g["rssi_bad"].rolling(window,min_periods=1).mean()
        gap=g.index.to_series().diff().dt.total_seconds().fillna(0)
        g["gap_sec"]=gap.values; g["w_gap_mean"]=g["gap_sec"].rolling(window,min_periods=1).mean()
        # Fixed known rooms expected by training
        for r in ["Arredores","Corredor","Enfermaria","Recepção"]:
            s=(g["sensor_room"]==r).astype(int)
            g[f"prop_{r}"]=s.rolling(window,min_periods=1).mean()
        g["room_top_prop"]=g[[c for c in g.columns if c.startswith("prop_")]].max(axis=1)
        g["curr_sensor_room"]=g["sensor_room"]; g["curr_employee_id"]=g["employee_id"]; g["curr_imei"]=g["imei"]
        keep=["rssi_clip","rssi_bad","tod_sin","tod_cos","w_count","w_rssi_mean","w_rssi_std","w_rssi_min","w_rssi_max",
              "w_rssi_median","w_rssi_q90","w_rssi_q10","w_rssi_range","w_outlier_rate","gap_sec","w_gap_mean",
              "prop_Arredores","prop_Corredor","prop_Enfermaria","prop_Recepção","room_top_prop",
              "curr_sensor_room","curr_employee_id","curr_imei"]
        parts.append(g.reset_index()[["timestamp","patient_id"]+keep])
    feat=pd.concat(parts,ignore_index=True)
    # Online unsupervised calibration
    med=feat.groupby("curr_imei")["rssi_clip"].transform("median")
    q1=feat.groupby("curr_imei")["rssi_clip"].transform(lambda s:s.quantile(0.25))
    q3=feat.groupby("curr_imei")["rssi_clip"].transform(lambda s:s.quantile(0.75))
    iqr=(q3-q1).replace(0,np.nan)
    gmed=feat["rssi_clip"].median()
    giqr=feat["rssi_clip"].quantile(0.75)-feat["rssi_clip"].quantile(0.25)
    if giqr == 0: giqr = 1
    feat["rssi_centered_online"]=feat["rssi_clip"]-med.fillna(gmed)
    feat["rssi_scaled_online"]=feat["rssi_centered_online"]/iqr.fillna(giqr)
    feat["w_mean_centered_online"]=feat["w_rssi_mean"]-med.fillna(gmed).values
    return feat.sort_values(["patient_id","timestamp"])

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bundle is not None}

@app.post("/predict")
def predict(req: InferenceRequest):
    if bundle is None:
        return {"error": "model.joblib não encontrado. Treine e copie o artefato para o contêiner."}
    rows = [r.model_dump() for r in req.telemetry]
    if not rows:
        return {"error": "Payload vazio"}
    df = pd.DataFrame(rows)
    feat = make_features(df, window=f"{req.window_seconds}s")
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]
    classes = np.array(bundle["classes"])
    # Ensure all expected columns exist
    for c in feature_cols:
        if c not in feat.columns:
            feat[c] = 0 if c not in cat_cols else "UNKNOWN"
    X = feat[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    proba = model.predict_proba(X)
    pred_idx = np.argmax(proba, axis=1)
    pred = classes[pred_idx]
    conf = proba.max(axis=1)
    # Last event per patient
    result = []
    for pid, g in feat.assign(pred=pred, confidence=conf).groupby("patient_id", sort=False):
        last = g.sort_values("timestamp").iloc[-1]
        result.append({
            "patient_id": pid,
            "predicted_room": str(last["pred"]),
            "confidence": float(last["confidence"]),
            "timestamp_reference": str(last["timestamp"]),
        })
    # Optional smoothing over the request batch
    for item in result:
        pid = item["patient_id"]
        gp = feat.assign(pred=pred, confidence=conf).query("patient_id == @pid").sort_values("timestamp")
        vals = gp["pred"].tolist(); cfs = gp["confidence"].tolist()
        scores = Counter()
        for i,(v,cf) in enumerate(zip(vals[-5:], cfs[-5:])):
            scores[v] += cf * (1 + 0.15*i)
        item["predicted_room_smoothed5"] = scores.most_common(1)[0][0] if scores else item["predicted_room"]
    payload = {"predictions": result}
    if req.return_debug:
        payload["debug_last_rows"] = feat.tail(5).to_dict(orient="records")
    return payload
