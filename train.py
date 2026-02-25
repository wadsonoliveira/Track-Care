import pandas as pd, numpy as np, joblib, json
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder

WINDOW = "60s"

def make_features(df: pd.DataFrame, window: str = WINDOW) -> pd.DataFrame:
    d=df.copy()
    d["timestamp"]=pd.to_datetime(d["timestamp"])
    d=d.sort_values(["patient_id","timestamp"])
    d["rssi_clip"]=d["rssi"].clip(-110,-20)
    d["rssi_bad"]=((d["rssi"]>-20)|(d["rssi"]<-110)).astype(int)
    secs=d["timestamp"].dt.hour*3600+d["timestamp"].dt.minute*60+d["timestamp"].dt.second
    d["tod_sin"]=np.sin(2*np.pi*secs/86400)
    d["tod_cos"]=np.cos(2*np.pi*secs/86400)
    parts=[]; rooms=sorted(d["sensor_room"].unique())
    for pid,g in d.groupby("patient_id", sort=False):
        g=g.sort_values("timestamp").copy().set_index("timestamp")
        rr=g["rssi_clip"].rolling(window,min_periods=1)
        g["w_count"]=rr.count(); g["w_rssi_mean"]=rr.mean(); g["w_rssi_std"]=rr.std().fillna(0)
        g["w_rssi_min"]=rr.min(); g["w_rssi_max"]=rr.max(); g["w_rssi_median"]=rr.median()
        g["w_rssi_q90"]=rr.quantile(0.9); g["w_rssi_q10"]=rr.quantile(0.1); g["w_rssi_range"]=g["w_rssi_max"]-g["w_rssi_min"]
        g["w_outlier_rate"]=g["rssi_bad"].rolling(window,min_periods=1).mean()
        gap=g.index.to_series().diff().dt.total_seconds().fillna(0)
        g["gap_sec"]=gap.values; g["w_gap_mean"]=g["gap_sec"].rolling(window,min_periods=1).mean()
        for r in rooms:
            s=(g["sensor_room"]==r).astype(int); g[f"prop_{r}"]=s.rolling(window,min_periods=1).mean()
        prop_cols=[f"prop_{r}" for r in rooms]; g["room_top_prop"]=g[prop_cols].max(axis=1)
        g["curr_sensor_room"]=g["sensor_room"]; g["curr_employee_id"]=g["employee_id"]; g["curr_imei"]=g["imei"]
        g["target"]=g.get("actual_patient_room")
        keep=["rssi_clip","rssi_bad","tod_sin","tod_cos","w_count","w_rssi_mean","w_rssi_std","w_rssi_min","w_rssi_max",
              "w_rssi_median","w_rssi_q90","w_rssi_q10","w_rssi_range","w_outlier_rate","gap_sec","w_gap_mean",
              "curr_sensor_room","curr_employee_id","curr_imei","target"]+prop_cols
        parts.append(g.reset_index()[["timestamp","patient_id"]+keep])
    feat=pd.concat(parts,ignore_index=True)
    return feat

def add_online_calibration(feat: pd.DataFrame) -> pd.DataFrame:
    feat = feat.copy()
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
    return feat

def train(train_csv: str, model_path: str = "model.joblib", meta_path: str = "model_meta.json"):
    raw = pd.read_csv(train_csv)
    feat = add_online_calibration(make_features(raw))
    y = feat["target"].astype(str)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    cat_cols=["curr_sensor_room","curr_employee_id"]
    feature_cols=[c for c in feat.columns if c not in ["timestamp","patient_id","target","curr_imei"]]
    # Keep curr_imei out to improve unseen-device generalization
    use_cols=[c for c in feature_cols if c != "curr_imei"]
    for c in cat_cols:
        feat[c]=feat[c].astype("category")
    X = feat[use_cols].copy()
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(le.classes_),
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X, y_enc, categorical_feature=cat_cols)
    joblib.dump({"model": model, "classes": le.classes_.tolist(), "feature_cols": use_cols, "cat_cols": cat_cols}, model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"window": WINDOW, "classes": le.classes_.tolist(), "feature_cols": use_cols, "cat_cols": cat_cols}, f, ensure_ascii=False, indent=2)
    print(f"Saved model to {model_path}")

if __name__ == "__main__":
    train("telemetria_track_care_treino.csv")
