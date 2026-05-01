# System Card — ML Fraud Detection Platform

> Referência: adaptado de Mitchell et al. (2019) e diretrizes do NIST AI RMF.

---

## Visão Geral do Sistema

| Campo | Valor |
|---|---|
| **Nome** | ML Fraud Detection Platform |
| **Versão** | 0.0.1 |
| **Propósito** | Detecção automatizada de fraudes em transações financeiras do dataset IEEE-CIS |
| **Domínio** | Segurança financeira / anti-fraude |
| **Owner** | pedrohenrique.levada@gmail.com |
| **Risk Level** | High — decisões com impacto financeiro direto |

---

## Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                    CAMADA DE INGESTÃO                       │
│  DVC (versionamento) → MinIO S3 (data lake Delta Lake)     │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                 CAMADA DE FEATURES                          │
│  IEEEFeatureTransformer → Feast (offline: PostgreSQL)       │
│                         → Feast (online: SQLite)            │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                 CAMADA DE MODELOS                           │
│  LightGBM Pipeline → MLflow Tracking → MLflow Registry      │
│  Airflow DAG: transform_data >> train_and_log (daily)       │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                 CAMADA DE SERVING                           │
│  FastAPI /fv/predict → Guardrails (input/output)            │
│  FastAPI /agent/chat → ReAct Agent → RAG (FAISS)            │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                 CAMADA DE OBSERVABILIDADE                   │
│  Prometheus → Grafana (dashboard)                           │
│  Evidently (drift detection) → relatórios HTML              │
│  Delta Lake (inference_logs) → auditoria                    │
└─────────────────────────────────────────────────────────────┘
```

---

## Componentes e Responsabilidades

| Componente | Tecnologia | Responsabilidade |
|---|---|---|
| Data Lake | Delta Lake + MinIO (S3-compatible) | Persistência de dados RAW, GOLD e logs de inferência |
| Feature Store Offline | Feast + PostgreSQL | Point-in-time join para treinamento |
| Feature Store Online | Feast + SQLite | Serving de features em tempo real para inferência |
| Versionamento de Dados | DVC | Rastreabilidade de datasets RAW |
| Pipeline de Treino | sklearn Pipeline + LightGBM | Pré-processamento + classificação |
| Experiment Tracking | MLflow | Métricas, parâmetros, artefatos, model registry |
| Orquestração | Apache Airflow 3.x | DAG diário de transformação + retreinamento |
| API de Serving | FastAPI + uvicorn | Endpoints de predição, treino e feature view |
| Agente LLM | LangChain ReAct + Gemini | Interface em linguagem natural para analistas |
| RAG | FAISS + HuggingFace Embeddings | Base de conhecimento de padrões de fraude |
| Guardrails | Presidio + regex | Proteção contra prompt injection e vazamento de PII |
| Monitoramento | Prometheus + Grafana | Latência, throughput, drift de features |
| Drift Detection | Evidently | Detecção de data drift e concept drift |
| CI/CD | GitHub Actions | lint → test → build → deploy (staging) |
| Logs | Loki + Promtail + Grafana | Agregação e visualização de logs |

---

## Fluxos Principais

### Fluxo de Inferência Online (`/fv/predict`)

```
Requisição HTTP (transaction_id)
  → InputGuardrail.validate()
  → Feast.get_online_features(fraud_master_view, transaction_id)
  → IEEEFeatureTransformer (via Pipeline)
  → LGBMClassifier.predict_proba()
  → Prometheus metrics (latência, probabilidade, predição)
  → Delta Lake inference_logs (auditoria)
  → OutputGuardrail.sanitize()
  → Resposta: {is_fraud, fraud_probability, model_version, inference_time_ms}
```

### Fluxo de Retreinamento (Airflow DAG `ml_fraud_pipeline`)

```
Scheduler (@daily)
  → transform_data: RAW (S3) → GOLD (Delta Lake) + registro feature view
  → train_and_log: GOLD → MLflow (métricas + modelo) + Model Registry
```

### Fluxo de Análise por Linguagem Natural (`/agent/chat`)

```
Mensagem do analista
  → InputGuardrail (anti-injection + domínio)
  → ReAct Agent (Gemini)
    ├── predict_fraud(transaction_id) → /fv/predict
    ├── get_transaction_features(transaction_id) → Feast online store
    ├── search_fraud_patterns(query) → RAG (FAISS)
    └── get_model_performance() → MLflow Registry
  → OutputGuardrail (Presidio PII)
  → Resposta + intermediate_steps
```

---

## Dependências Externas

| Serviço | Uso | Criticidade |
|---|---|---|
| MinIO (S3) | Data lake, MLflow artifacts, Feast registry | **Crítico** — sem MinIO, ingestão e serving falham |
| PostgreSQL (Feast) | Offline feature store | **Alto** — necessário para retreinamento |
| MLflow Server | Model registry, experiment tracking | **Alto** — necessário para carregar modelos |
| Google Gemini API | LLM do agente ReAct | **Médio** — agente fica indisponível, serving de ML continua |
| HuggingFace Hub | Download de modelo de embeddings | **Baixo** — índice FAISS é cacheado localmente |

---

## Análise de Risco

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Degradação do modelo (drift) | Média | Alto | Evidently + alertas Prometheus + retreinamento Airflow |
| SPOF no MinIO | Baixa | Crítico | Volume Docker persistente; recomendado backup S3 externo |
| Prompt Injection no agente | Média | Alto | InputGuardrail com 10 padrões de injeção |
| Vazamento de PII no output | Baixa | Alto | OutputGuardrail com Presidio (CPF, email, telefone, cartão) |
| Falso negativo (fraude não detectada) | Média | Alto | Monitoramento de recall; threshold ajustável |
| Falso positivo (legítima bloqueada) | Média | Médio | Monitoramento de precision; revisão manual disponível |

---

## Limitações do Sistema

1. **Dataset específico**: treinado exclusivamente no IEEE-CIS dataset. Performance em outros domínios de fraude não foi avaliada.
2. **Latência do agente**: o agente ReAct com Gemini tem latência variável (~2–10s por consulta) dependendo do número de iterações ReAct.
3. **Online store SQLite**: não adequado para produção com alta concorrência; adequado para demonstração e staging.
4. **Retreinamento sem validação automática de champion-challenger**: a promoção para produção requer intervenção manual.
5. **Ausência de autenticação na API**: os endpoints não têm autenticação implementada — não deploy em produção sem adicionar OAuth/API Key.

---

## Conformidade

| Requisito | Status | Detalhes |
|---|---|---|
| LGPD | Parcial | Ver `docs/LGPD_PLAN.md` |
| OWASP LLM Top 10 | Parcial | Ver `docs/OWASP_MAPPING.md` |
| MLOps Maturity Level 2 | Sim | MLflow Registry, CI/CD, drift detection, feature store |
| Auditabilidade | Sim | Inference logs em Delta Lake, MLflow lineage completo |
| Explicabilidade | Parcial | Feature importance via LightGBM; SHAP não implementado |
