from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---- Parsing helpers ----

def split_latlon(series: pd.Series) -> pd.DataFrame:
    """Split a 'lat,lon' string column into numeric lat/lon columns."""
    parts = series.fillna("").astype(str).str.split(",", expand=True)
    lat = pd.to_numeric(parts[0].str.strip(), errors="coerce")
    lon = pd.to_numeric(parts[1].str.strip(), errors="coerce")
    return pd.DataFrame({"sensor_lat": lat, "sensor_lon": lon}, index=series.index)


# ---- Feature engineering ----

@dataclass(frozen=True)
class FeatureConfig:
    window: str = "60s"
    rssi_clip_low: float = -110.0
    rssi_clip_high: float = -20.0
    ewm_alpha: float = 0.08


def prepare_base_table(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Basic cleaning, sorting and generic features (no look-ahead)."""
    data = df.copy()

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)

    if "sensor_lat" not in data.columns or "sensor_lon" not in data.columns:
        ll = split_latlon(data.get("sensor_latlong"))
        data["sensor_lat"] = ll["sensor_lat"]
        data["sensor_lon"] = ll["sensor_lon"]

    # RSSI: clip + flags
    data["rssi_clip"] = data["rssi"].clip(cfg.rssi_clip_low, cfg.rssi_clip_high)
    data["rssi_outlier_hi"] = (data["rssi"] > cfg.rssi_clip_high).astype("int8")
    data["rssi_outlier_lo"] = (data["rssi"] < cfg.rssi_clip_low).astype("int8")
    data["rssi_floor_115"] = np.isclose(data["rssi"], -115.0).astype("int8")
    data["rssi_bad"] = (data["rssi_outlier_hi"] | data["rssi_outlier_lo"]).astype("int8")

    # Time-of-day cyclic encoding
    secs = (
        data["timestamp"].dt.hour * 3600
        + data["timestamp"].dt.minute * 60
        + data["timestamp"].dt.second
    )
    data["tod_sin"] = np.sin(2 * np.pi * secs / 86400)
    data["tod_cos"] = np.cos(2 * np.pi * secs / 86400)

    return data


def add_rolling_features_by_patient(
    data: pd.DataFrame,
    cfg: FeatureConfig,
    known_sensor_rooms: List[str],
) -> pd.DataFrame:
    """Rolling window features per patient (causal)."""
    parts: List[pd.DataFrame] = []

    for _, g in data.groupby("patient_id", sort=False):
        g = g.sort_values("timestamp").copy().set_index("timestamp")

        rr = g["rssi_clip"].rolling(cfg.window, min_periods=1)
        g["w_count"] = rr.count()
        g["w_rssi_mean"] = rr.mean()
        g["w_rssi_std"] = rr.std().fillna(0.0)
        g["w_rssi_min"] = rr.min()
        g["w_rssi_max"] = rr.max()
        g["w_rssi_median"] = rr.median()
        g["w_rssi_q10"] = rr.quantile(0.10)
        g["w_rssi_q90"] = rr.quantile(0.90)
        g["w_rssi_range"] = g["w_rssi_max"] - g["w_rssi_min"]

        g["w_outlier_rate"] = g["rssi_bad"].rolling(cfg.window, min_periods=1).mean()
        g["w_floor115_rate"] = g["rssi_floor_115"].rolling(cfg.window, min_periods=1).mean()

        # time gaps
        gap_sec = g.index.to_series().diff().dt.total_seconds().fillna(0.0)
        g["gap_sec"] = gap_sec.values
        g["w_gap_mean"] = g["gap_sec"].rolling(cfg.window, min_periods=1).mean()

        # Sensor-room proportions within the window
        sensor_room_str = g["sensor_room"].astype(str)
        for room in known_sensor_rooms:
            is_room = (sensor_room_str == room).astype("int8")
            g[f"prop_sensor_room__{room}"] = is_room.rolling(cfg.window, min_periods=1).mean()

        # Track unknown rooms
        is_known = sensor_room_str.isin(known_sensor_rooms).astype("int8")
        g["prop_sensor_room__OTHER"] = (1 - is_known).rolling(cfg.window, min_periods=1).mean()

        prop_cols = [c for c in g.columns if c.startswith("prop_sensor_room__")]
        g["sensor_room_top_prop"] = g[prop_cols].max(axis=1)

        # Context columns (kept as categorical)
        g["curr_sensor_room"] = g["sensor_room"].astype(str)
        g["curr_employee_id"] = g["employee_id"].astype(str)

        parts.append(g.reset_index())

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    return out


def add_causal_imei_calibration_ewm(data: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Device calibration without look-ahead using EWMA/EWSTD per IMEI."""
    out = data.sort_values(["imei", "timestamp"]).copy()

    # EW mean/std per IMEI (includes current row; valid for online inference)
    out["imei_rssi_ewm_mean"] = (
        out.groupby("imei", sort=False)["rssi_clip"]
        .transform(lambda s: s.ewm(alpha=cfg.ewm_alpha, adjust=False).mean())
    )
    out["imei_rssi_ewm_std"] = (
        out.groupby("imei", sort=False)["rssi_clip"]
        .transform(lambda s: s.ewm(alpha=cfg.ewm_alpha, adjust=False).std())
    )

    global_std = float(out["rssi_clip"].std()) if out["rssi_clip"].std() and out["rssi_clip"].std() > 0 else 1.0
    out["imei_rssi_ewm_std"] = out["imei_rssi_ewm_std"].fillna(global_std).replace(0.0, global_std)
    out["imei_seen_count"] = out.groupby("imei", sort=False).cumcount() + 1

    out["rssi_centered_imei"] = out["rssi_clip"] - out["imei_rssi_ewm_mean"]
    out["rssi_scaled_imei"] = out["rssi_centered_imei"] / out["imei_rssi_ewm_std"]
    out["w_mean_centered_imei"] = out["w_rssi_mean"] - out["imei_rssi_ewm_mean"]

    out = out.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    return out


def build_feature_table(
    df: pd.DataFrame,
    cfg: Optional[FeatureConfig] = None,
    known_sensor_rooms: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """End-to-end features used by BOTH training and inference."""
    cfg = cfg or FeatureConfig()
    base = prepare_base_table(df, cfg)
    rooms = known_sensor_rooms or sorted(base["sensor_room"].dropna().astype(str).unique().tolist())

    feat = add_rolling_features_by_patient(base, cfg=cfg, known_sensor_rooms=rooms)
    feat = add_causal_imei_calibration_ewm(feat, cfg=cfg)
    return feat, rooms


def default_feature_columns(known_sensor_rooms: List[str]) -> List[str]:
    """Stable feature schema used in the model bundle."""
    prop_cols = [f"prop_sensor_room__{r}" for r in known_sensor_rooms] + ["prop_sensor_room__OTHER"]
    numeric = [
        "rssi_clip", "rssi_bad", "rssi_outlier_hi", "rssi_outlier_lo", "rssi_floor_115",
        "tod_sin", "tod_cos",
        "w_count", "w_rssi_mean", "w_rssi_std", "w_rssi_min", "w_rssi_max",
        "w_rssi_median", "w_rssi_q10", "w_rssi_q90", "w_rssi_range",
        "w_outlier_rate", "w_floor115_rate", "gap_sec", "w_gap_mean",
        "sensor_room_top_prop",
        "imei_rssi_ewm_mean", "imei_rssi_ewm_std", "imei_seen_count",
        "rssi_centered_imei", "rssi_scaled_imei", "w_mean_centered_imei",
    ] + prop_cols

    categorical = ["curr_sensor_room", "curr_employee_id"]
    return numeric + categorical


def categorical_columns() -> List[str]:
    return ["curr_sensor_room", "curr_employee_id"]
