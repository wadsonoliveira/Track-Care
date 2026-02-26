# Justificativa técnica — Track&Care (baseline)

## 1) Por que janelamento temporal de 60 segundos?
O RSSI BLE é instável (multipercurso, reflexões, orientação do corpo, interferência).  
Uma predição baseada em uma leitura única tende a "saltar" de sala para sala.

**60s** foi escolhido como compromisso entre:
- **estabilidade**: estatísticas robustas (média/mediana/quantis) ficam menos sensíveis a picos;
- **latência**: ainda é aceitável para monitoramento semi-real (minuto a minuto);
- **densidade de dados**: para o dataset do desafio, 60s fornece amostras suficientes para rolling stats sem esvaziar a janela.

No código, a janela pode ser ajustada (`--window 120s`, por exemplo) para testar trade-offs.

## 2) Papel do IMEI (device bias)
A mesma distância pode produzir RSSIs diferentes em smartphones distintos (antena, ganho, chipset, firmware).
Se o modelo usar o **IMEI como categoria**, ele pode:
- "memorizar" offsets específicos dos devices vistos (overfit);
- falhar em um IMEI novo.

### Estratégia adotada
- **IMEI não entra como feature categórica.**
- IMEI é usado apenas para **calibração não supervisionada e causal**:
  - EWMA (média móvel exponencial) e EWSTD do RSSI por IMEI;
  - features normalizadas: `rssi_centered_imei`, `rssi_scaled_imei`.

Isso ajuda a remover o "offset" do hardware sem viciar o modelo em IDs.

## 3) Papel de employee_id
`employee_id` pode capturar o contexto operacional (rotas e rotinas da equipe), o que pode ajudar.
Ao mesmo tempo, pode virar atalho se a coleta for muito enviesada (um funcionário quase sempre perto do mesmo paciente).

### Estratégia adotada
- Mantido como feature categórica (`curr_employee_id`), mas:
  - avaliado em validação por IMEI (foco em generalização de device);
  - pronto para ser removido se houver evidência de overfit por rotina.

## 4) Outliers e leituras fisicamente improváveis
O pipeline faz:
- clipping de RSSI em [-110, -20] dBm (faixa conservadora);
- flags (`rssi_bad`, `rssi_floor_115`) para que o modelo aprenda a lidar com leituras suspeitas.

## 5) Pós-processamento (opcional)
A API oferece suavização simples (`smoothing_window`) dentro do lote recebido.
Em produção, isso pode evoluir para:
- suavização por confiança,
- filtro baseado em grafo de adjacência (planta da clínica),
- HMM/CRF para transições de estados.

O baseline mantém o pós-processamento simples e transparente.
