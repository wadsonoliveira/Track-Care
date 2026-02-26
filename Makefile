.PHONY: install test train eval api

install:
	pip install -r requirements.txt
	pip install -e .

test:
	python -m pytest -q

train:
	python scripts/train.py --train_csv telemetria_track_care_treino.csv

eval:
	python scripts/evaluate.py --train_csv telemetria_track_care_treino.csv --out_json artifacts/metrics_summary.json

api:
	uvicorn app:app --reload --port 8000
