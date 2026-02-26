import pandas as pd

from trackcare.features import FeatureConfig, build_feature_table, default_feature_columns, categorical_columns


def test_build_feature_table_minimal():
    df = pd.DataFrame([
        {
            "timestamp": "2025-01-01 08:00:00",
            "patient_id": "p1",
            "imei": "i1",
            "employee_id": "e1",
            "sensor_latlong": "-5.0, -35.0",
            "sensor_room": "Corredor",
            "rssi": -80.0,
            "actual_patient_room": "Quarto 1",
        },
        {
            "timestamp": "2025-01-01 08:00:10",
            "patient_id": "p1",
            "imei": "i1",
            "employee_id": "e1",
            "sensor_latlong": "-5.0, -35.0",
            "sensor_room": "Corredor",
            "rssi": -82.0,
            "actual_patient_room": "Quarto 1",
        },
    ])

    cfg = FeatureConfig(window="60s")
    feat, rooms = build_feature_table(df, cfg=cfg, known_sensor_rooms=None)

    assert len(feat) == 2
    assert "rssi_clip" in feat.columns
    assert "rssi_scaled_imei" in feat.columns

    feature_cols = default_feature_columns(rooms)
    cat_cols = categorical_columns()

    # Schema completeness
    for c in feature_cols:
        assert c in feat.columns, f"Missing column: {c}"

    # Categorical columns exist
    for c in cat_cols:
        assert c in feat.columns
