from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trackcare.features import FeatureConfig
from trackcare.modeling import evaluate_leave_one_imei_out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Track&Care model using Leave-One-IMEI-Out")
    p.add_argument("--train_csv", type=str, required=True, help="Path to training CSV")
    p.add_argument("--out_json", type=str, default="artifacts/metrics_summary.json")
    p.add_argument("--window", type=str, default="60s")
    p.add_argument("--ewm_alpha", type=float, default=0.08)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.train_csv)
    cfg = FeatureConfig(window=args.window, ewm_alpha=args.ewm_alpha)
    metrics = evaluate_leave_one_imei_out(df, cfg=cfg, random_state=args.random_state)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ Metrics saved to: {out_path}")
    print(json.dumps(metrics["core_model"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
