FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY app.py train.py ./
COPY docker_start.sh ./

# Dataset (pequeno) incluído para permitir treino on-start na demo do desafio.
COPY telemetria_track_care_treino.csv ./

# Pasta de modelos (o container treina se não existir model.joblib)
RUN mkdir -p models

EXPOSE 8000
ENV MODEL_PATH=models/model.joblib
ENV TRAIN_ON_START=1
ENV TRAIN_CSV=telemetria_track_care_treino.csv

CMD ["/app/docker_start.sh"]
