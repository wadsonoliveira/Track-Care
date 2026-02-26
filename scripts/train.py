from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trackcare.features import FeatureConfig
from trackcare.modeling import train_model, save_bundle


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Track&Care core model (LightGBM multiclass)")
    p.add_argument("--train_csv", type=str, required=True, help="Path to training CSV")
    p.add_argument("--model_path", type=str, default="models/model.joblib", help="Where to save model bundle")
    p.add_argument("--meta_path", type=str, default="models/model_meta.json", help="Where to save metadata JSON")
    p.add_argument("--window", type=str, default="60s", help="Rolling window (e.g. 60s, 120s)")
    p.add_argument("--ewm_alpha", type=float, default=0.08, help="Alpha for IMEI EWMA/EWSTD")
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    train_csv = Path(args.train_csv)
    if not train_csv.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv}")

    df = pd.read_csv(train_csv)
    cfg = FeatureConfig(window=args.window, ewm_alpha=args.ewm_alpha)

    bundle, _ = train_model(df, cfg=cfg, random_state=args.random_state)

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_bundle(bundle, str(model_path))

    meta = {
        "window": cfg.window,
        "ewm_alpha": cfg.ewm_alpha,
        "classes": bundle["classes"],
        "feature_cols": bundle["feature_cols"],
        "cat_cols": bundle["cat_cols"],
        "known_sensor_rooms": bundle["known_sensor_rooms"],
    }
    meta_path = Path(args.meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ Model bundle saved to: {model_path}")
    print(f"✅ Metadata saved to: {meta_path}")


if __name__ == "__main__":
    main()
