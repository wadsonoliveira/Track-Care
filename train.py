"""Backward-compatible entrypoint.

You can run:
    python train.py --train_csv telemetria_track_care_treino.csv

Internally it delegates to scripts/train.py (clean CLI).
"""

from scripts.train import main

if __name__ == "__main__":
    main()
