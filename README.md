# Track&Care — Solução Base (Desafio de ML)

Este repositório entrega uma solução end-to-end para **localização indoor** a partir de telemetria BLE (RSSI),
com foco em **robustez para aparelhos novos (IMEI não visto)** e com uma entrega de engenharia pronta para demo/produção.

## ✅ O que está entregue (mapeado aos requisitos do desafio)

### A) Datalização + EDA (Notebook Python)
- Notebook: `notebooks/01_eda_and_training.ipynb`
  - tratamento de outliers (RSSI fisicamente impossível / clipping)
  - análise de correlação (numéricas + categóricas via encoding)
  - análise do *device bias* (RSSI muda por IMEI)

### B) Modelo + Validação para IMEI novo
- Modelo multiclasses: **LightGBM**
- Validação: **Leave-One-Group-Out por IMEI** (simula celular novo)
- Métricas podem ser reproduzidas via: `python scripts/evaluate.py --train_csv ...`

### C) Deploy (API + Docker)
- FastAPI: `src/trackcare/api.py` (entrypoint: `app.py`)
- Dockerfile funcional: `Dockerfile`
- Endpoint: `POST /predict` retorna sala predita + confiança

### D) Justificativa técnica
- Documento: `docs/technical_note.md`
  - janelamento temporal (60s)
  - papel de `imei` e `employee_id`
  - decisões para evitar overfit/leakage

---

## Quickstart (local)

### 1) Instalar dependências
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2) Treinar o modelo
```bash
python scripts/train.py --train_csv telemetria_track_care_treino.csv
```
Gera:
- `models/model.joblib`
- `models/model_meta.json`

### 3) Avaliar (Leave-One-IMEI-Out)
```bash
python scripts/evaluate.py --train_csv telemetria_track_care_treino.csv --out_json artifacts/metrics_summary.json
```

### 4) Rodar API
```bash
uvicorn app:app --reload --port 8000
```

Teste:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```

---

## Docker

Build:
```bash
docker build -t trackcare-api .
```

Run:
```bash
docker run -p 8000:8000 trackcare-api
```

Por padrão, se `models/model.joblib` não existir, o container **treina no startup** usando o CSV incluído.
Para desativar isso (modo estritamente produção):
```bash
docker run -p 8000:8000 -e TRAIN_ON_START=0 trackcare-api
```

---

## Estrutura do projeto

- `src/trackcare/features.py` — engenharia de features (compartilhada treino/inferência)
- `src/trackcare/modeling.py` — treino e validação
- `src/trackcare/api.py` — FastAPI
- `scripts/` — CLIs (train/evaluate/export_features)
- `notebooks/` — EDA e exploração
- `docs/technical_note.md` — justificativa técnica

---

## Observações de engenharia (para avaliadores)

- **Sem drift de features**: a API reutiliza as mesmas funções do treino.
- **Sem mascarar falhas**: o container treina no startup se o modelo não existir (e falha explicitamente se o treino falhar).
- **Generalização**: `imei` não entra como categoria no modelo; entra via **calibração causal EWMA/EWSTD** do RSSI.
