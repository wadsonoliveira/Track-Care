# Track&Care – Solução Base (Desafio de ML)

Este pacote contém uma solução de referência para o desafio de localização indoor via telemetria BLE.

## Conteúdo
- `train_features_rolling_60s.csv`: conjunto de treinamento engenheirado (janelamento causal de 60s)
- `fold_assignment_leave_one_imei_out.csv`: split de validação Leave-One-IMEI-Out (simula celular novo)
- `oof_predictions_core_model.csv`: predições out-of-fold do modelo core
- `metrics_summary.json`: métricas resumidas
- `train.py`: pipeline de treino (LightGBM)
- `app.py`: API de inferência FastAPI
- `Dockerfile`
- `requirements.txt`

## Estratégia resumida
1. Tratamento de RSSI fisicamente impossível e clipping
2. Janelamento causal de 60s por paciente
3. Features de estatísticas de RSSI + proporção de `sensor_room`
4. Calibração online não supervisionada por IMEI (mediana/IQR)
5. Validação `LeaveOneGroupOut` por IMEI

## Métrica (modelo core, sem `patient_id`)
- Accuracy OOF (raw): ~0.6556
- Macro-F1 OOF (raw): ~0.3466
- Accuracy OOF (smoothing5): ~0.7254
- Macro-F1 OOF (smoothing5): ~0.3192

## Observação
Um modelo "personalizado" usando `patient_id` melhora bastante a acurácia (~0.877), mas pode reduzir generalização para pacientes novos; portanto, deve ser tratado como camada opcional, não como fonte principal.
