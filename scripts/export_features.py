from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trackcare.features import FeatureConfig, build_feature_table


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export engineered training table (rolling features)")
    p.add_argument("--train_csv", type=str, required=True)
    p.add_argument("--out_csv", type=str, default="artifacts/train_features_rolling_60s.csv")
    p.add_argument("--window", type=str, default="60s")
    p.add_argument("--ewm_alpha", type=float, default=0.08)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.train_csv)
    cfg = FeatureConfig(window=args.window, ewm_alpha=args.ewm_alpha)

    feat, _ = build_feature_table(df, cfg=cfg, known_sensor_rooms=None)

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(out, index=False)

    print(f"✅ Features saved to: {out} ({out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
