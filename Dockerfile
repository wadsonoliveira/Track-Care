FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY train.py .
COPY telemetria_track_care_treino.csv ./

# Opcional: treinar no build (para desafios/demo). Em produção, preferir artefato versionado.
RUN python train.py || true

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
