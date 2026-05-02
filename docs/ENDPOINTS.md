# API Endpoints — ML Platform Fraud Detection

Base URL: `http://localhost:8000`

Documentação interativa (Swagger): http://localhost:8000/docs

---

## Healthcheck

### `GET /ping`
Verifica disponibilidade da API.

**Response `200`**
```json
{ "message": "Pong!" }
```

---

### `GET /metrics`
Retorna métricas no formato Prometheus (text/plain).

**Response `200`** — texto Prometheus scrape-ready:
```
model_inference_duration_seconds_count 42
ragas_faithfulness 0.87
data_drift_share{drift_type="online"} 12.5
...
```

---

## Pipeline de Dados

### `POST /transform-dataset`
Aciona a transformação RAW → GOLD em background (assíncrono).

**Request body**
```json
{
  "raw_path": "s3://fraud-lake/raw/train_transaction.csv",
  "gold_path": "data/processed/fraud_table",
  "limit": 50000
}
```

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `raw_path` | string | `s3://fraud-lake/raw/train_transaction.csv` | Caminho S3 do CSV bruto |
| `gold_path` | string | `gold/fraud_table` | Destino da Delta Table Gold |
| `limit` | int | `50000` | Máximo de linhas a processar |

**Response `200`**
```json
{
  "status": "initiated",
  "message": "Transformação de dataset iniciada em background",
  "config": { "raw_path": "...", "gold_path": "...", "limit": 50000 }
}
```

---

### `POST /sync-dataset`
Sincroniza o online store do Feast (materializa features recentes).

**Response `200`**
```json
{ "status": "ok" }
```

---

## Feature Store

### `POST /feature-view/register`
Registra uma Feature View no Feast a partir de um arquivo Parquet/CSV.

**Request body**
```json
{
  "name": "fraud_master_view",
  "entity_name": "TransactionID",
  "entity_join_key": "TransactionID",
  "path": "data/gold/fraud_master.parquet",
  "schema_fields": [
    { "name": "TransactionAmt", "dtype": "float32" },
    { "name": "ProductCD", "dtype": "string" }
  ]
}
```

| Campo | Tipo | Descrição |
|---|---|---|
| `name` | string | Nome único da Feature View no Feast |
| `entity_name` | string | Nome da entidade chave |
| `entity_join_key` | string | Coluna de join no dataset |
| `path` | string | Caminho local ou S3 do arquivo de dados |
| `schema_fields` | array | Lista de campos com nome e tipo |

**Response `200`**
```json
{
  "status": "success",
  "view_name": "fraud_master_view",
  "online_enabled": true
}
```

---

## Treinamento

### `POST /train`
Aciona treinamento do modelo em background.

**Request body**
```json
{
  "model_type": "lightgbm",
  "params": {
    "n_estimators": 120,
    "learning_rate": 0.05,
    "num_leaves": 64,
    "class_weight": "balanced",
    "random_state": 42
  },
  "data_version": "latest",
  "test_size": 0.2
}
```

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `model_type` | string | `"lightgbm"` | Tipo do modelo (`lightgbm`) |
| `params` | object | `{"n_estimators": 100, "learning_rate": 0.05}` | Hiperparâmetros do modelo |
| `data_version` | string | `"latest"` | Versão do dataset no Delta Lake |
| `test_size` | float | `0.2` | Proporção do conjunto de teste |

**Response `200`**
```json
{
  "message": "Treinamento iniciado em background",
  "dataset_version": "latest",
  "model": "lightgbm"
}
```

**Error `400`** — modelo inválido:
```json
{ "detail": "Modelo inválido" }
```

---

## Inferência

### `POST /fv/predict`
Realiza inferência online consultando features no Feast (online store).

**Query param**: `transaction_id` (int) — ID da transação no feature store.

**Exemplo**
```bash
curl -X POST "http://localhost:8000/fv/predict?transaction_id=2987004"
```

**Response `200`**
```json
{
  "transaction_id": 2987004,
  "is_fraud": 1,
  "fraud_probability": 0.9234,
  "model_version": "7",
  "inference_time_ms": 48.3
}
```

**Error `500`** — transação não encontrada no feature store ou modelo indisponível.

---

### `POST /predict`
Realiza predição a partir de payload tabular pré-processado (sem consulta ao Feast).

**Request body**
```json
{
  "features": [
    {
      "TransactionAmt": 150.0,
      "ProductCD": "W",
      "card4": "visa",
      "DeviceType": "desktop"
    }
  ],
  "model_version": "latest"
}
```

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `features` | array of objects | — | Lista de registros com as features do modelo |
| `model_version` | string | `"latest"` | Versão do modelo no MLflow Registry |

**Response `200`**
```json
{
  "predictions": [1],
  "model_info": { "name": "Fraud-Detection-Pipeline-Production", "version": "7" },
  "status": "success"
}
```

---

## Monitoramento

### `POST /drift/check`
Aciona verificação de drift online em background. Carrega dados de referência e inferências recentes, calcula drift com Evidently e publica métricas no Prometheus.

**Response `200`**
```json
{
  "status": "initiated",
  "message": "Verificação de drift iniciada em background."
}
```

As métricas ficam disponíveis em `/metrics` após conclusão:
- `data_drift_share{drift_type="online"}` — percentual de features com drift
- `data_drift_alerts_total{severity="warning"}` — drift > 30%
- `data_drift_alerts_total{severity="critical"}` — drift > 50%

---

### `POST /evaluation/ragas`
Aciona avaliação RAGAS do pipeline RAG em background. Avalia o agente contra o golden set e publica os 4 scores no Prometheus.

**Query param**: `max_pairs` (int, padrão: `5`) — número de pares do golden set a avaliar.

**Exemplo**
```bash
curl -X POST "http://localhost:8000/evaluation/ragas?max_pairs=10"
```

**Response `200`**
```json
{
  "status": "initiated",
  "message": "Avaliação RAGAS iniciada em background (10 pares).",
  "metrics_endpoint": "/metrics"
}
```

Métricas publicadas após conclusão:
- `ragas_faithfulness` — resposta fundamentada no contexto (0–1)
- `ragas_answer_relevancy` — resposta relevante para a pergunta (0–1)
- `ragas_context_precision` — contextos recuperados são pertinentes (0–1)
- `ragas_context_recall` — contextos cobrem a resposta esperada (0–1)

---

## Agente LLM

### `POST /agent/chat`
Endpoint do agente ReAct para análise de fraude em linguagem natural. O agente usa 4 tools: `predict_fraud`, `get_transaction_features`, `search_fraud_patterns` e `get_model_performance`.

**Request body**
```json
{
  "message": "analise a transação 2987004 e diga se há risco de fraude",
  "model": "gemini-2.5-flash"
}
```

| Campo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `message` | string | — | Pergunta do analista (deve ser do domínio de fraude) |
| `model` | string | `"gemini-2.5-flash"` | Modelo Gemini a utilizar |

**Response `200`**
```json
{
  "answer": "A transação 2987004 apresenta alto risco de fraude (92.3%)...",
  "steps": [
    {
      "action": "predict_fraud",
      "input": "2987004",
      "observation": "TransactionID 2987004: FRAUDE (probabilidade: 92.3%, modelo v7)"
    },
    {
      "action": "get_transaction_features",
      "input": "2987004",
      "observation": "{ \"TransactionAmt\": 550.0, \"DeviceType\": \"mobile\", ... }"
    }
  ]
}
```

**Error `400`** — mensagem fora do domínio de fraude ou padrão de injeção detectado:
```json
{ "detail": "Pergunta fora do escopo. Este assistente responde apenas sobre detecção de fraude..." }
```

**Error `500`** — falha no agente ou LLM indisponível.

---

## Exemplos com cURL

```bash
# Health check
curl http://localhost:8000/ping

# Predição online (Feast)
curl -X POST "http://localhost:8000/fv/predict?transaction_id=2987004"

# Chat com o agente
curl -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "quais os principais sinais de fraude CNP?"}'

# Iniciar treinamento
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "lightgbm", "params": {"n_estimators": 100}, "data_version": "latest"}'

# Verificar drift
curl -X POST http://localhost:8000/drift/check

# Ver métricas Prometheus
curl http://localhost:8000/metrics
```
