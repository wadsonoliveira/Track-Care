#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-models/model.joblib}"
TRAIN_ON_START="${TRAIN_ON_START:-1}"
TRAIN_CSV="${TRAIN_CSV:-telemetria_track_care_treino.csv}"

if [[ ! -f "$MODEL_PATH" ]]; then
  if [[ "$TRAIN_ON_START" == "1" ]]; then
    echo "[startup] Model not found at $MODEL_PATH. Training from $TRAIN_CSV..."
    PYTHONPATH=src python scripts/train.py \
      --train_csv "$TRAIN_CSV" \
      --model_path "$MODEL_PATH" \
      --meta_path "models/model_meta.json"
    echo "[startup] Training done. Starting API."
  else
    echo "[startup] Model not found at $MODEL_PATH and TRAIN_ON_START=0. Exiting." >&2
    exit 1
  fi
fi

exec uvicorn app:app --host 0.0.0.0 --port 8000
