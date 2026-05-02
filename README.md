# ML Platform — Detecção de Fraude IEEE-CIS

Plataforma MLOps completa para detecção de fraudes financeiras, desenvolvida como Datathon da Fase 05 do programa MLET (FIAP). Integra pipeline de dados, modelo de ML, agente LLM com RAG, observabilidade e governança em um único ambiente containerizado.

---

## Tecnologias Utilizadas

| Categoria | Tecnologia | Versão |
|---|---|---|
| **ML / Modelo** | LightGBM | ≥ 4.6 |
| **Feature Engineering** | Scikit-Learn Pipeline | ≥ 1.5 |
| **Experiment Tracking** | MLflow | ≥ 3.11 |
| **Feature Store** | Feast | 0.47.0 |
| **Data Lake** | Delta Lake (`deltalake`) | ≥ 1.5 |
| **Object Storage** | MinIO (S3-compatible) | latest |
| **Serving** | FastAPI + Uvicorn | ≥ 0.115 |
| **Orquestração** | Apache Airflow | 3.2.1 |
| **Agente LLM** | LangChain + Gemini 2.5 Flash | — |
| **RAG / Embeddings** | FAISS + Google Generative AI | — |
| **Guardrails** | Presidio (Microsoft) | ≥ 2.2 |
| **Observabilidade** | Prometheus + Grafana + Loki | latest |
| **Drift Detection** | Evidently | ≥ 0.4 |
| **Avaliação RAG** | RAGAS | ≥ 0.1 |
| **Banco de Dados** | PostgreSQL 16 | — |
| **Linguagem** | Python | 3.12 |
| **CI/CD** | GitHub Actions | — |

---

## O Modelo — LightGBM para Detecção de Fraude

### Dataset
O projeto utiliza o dataset **IEEE-CIS Fraud Detection** (~590k transações, 432 features). A taxa de fraude é de apenas **2.65%**, tornando o problema fortemente desbalanceado.

### Por que LightGBM?
O LightGBM foi escolhido como modelo principal pelos seguintes motivos:

- **Desempenho em dados tabulares**: supera redes neurais na maioria dos benchmarks com dados estruturados e heterogêneos como os do IEEE-CIS (features numéricas, categóricas, de identidade e de dispositivo)
- **Eficiência de memória**: algoritmo baseado em histogramas que lida bem com datasets de alta dimensionalidade
- **Suporte nativo a categorias**: aceita variáveis categóricas sem one-hot encoding explícito
- **Tratamento de desbalanceamento**: parâmetro `scale_pos_weight=36` penaliza falsos negativos de forma proporcional à proporção fraude/legítima

### Configuração do Modelo (EDA Baseline)

```python
params = {
    'objective': 'binary',
    'metric': 'auc',
    'scale_pos_weight': 36,      # ~1/taxa_fraude para compensar desbalanceamento
    'learning_rate': 0.05,
    'num_leaves': 31,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
}
```

### Seleção de Features

A seleção foi guiada pela análise exploratória completa em [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). Cada grupo de features foi validado estatisticamente contra a taxa de fraude antes de ser incluído no modelo.

#### Valor da Transação — `TransactionAmt`
A análise de densidade mostrou separação clara entre as distribuições de fraude e transações legítimas (escala logarítmica). A média de valor das fraudes é consistentemente superior à das transações normais em todas as categorias de produto. É o preditor individual mais forte do modelo.

#### Categoria de Produto — `ProductCD`
O produto **C (Digital/Cloud)** apresenta taxa de fraude de **10.4%** — 4× a média geral de 2.65%. Além disso, o ticket médio das fraudes neste segmento é 34% maior que o das transações legítimas, indicando ataques focados em produtos de maior liquidez digital.

| ProductCD | Taxa de Fraude | Observação |
|---|---|---|
| C (Digital) | ~10.4% | 4× a média — maior risco |
| H (Hotel) | ~2.3% | Frequente em Friendly Fraud |
| W (Web) | ~1.8% | Frequente em Friendly Fraud |

#### Bandeira e Tipo do Cartão — `card4`, `card6`
A análise por bandeira (visa, mastercard, discover, american express) e tipo (debit vs credit) revelou taxas de fraude significativamente diferentes entre grupos. Cartões de crédito apresentam risco superior a débito no dataset.

#### Domínio de E-mail — `P_emaildomain`
Filtrando domínios com mais de 100 transações, foram identificados domínios com taxa de fraude muito acima da média. Domínios temporários e anônimos (ex: `yopmail.com`, `protonmail.com`) concentram desproporcionalmente as fraudes, indicando tentativa de anonimização pelo fraudador.

#### CEP / Região — `addr1`
Análise de hotspots geográficos mostrou que determinadas regiões (`addr1`) concentram clusters de fraude, possivelmente associados a quadrilhas organizadas ou a vulnerabilidades específicas de determinados emissores.

#### Distância de Envio — `dist1`
Representa a distância entre o endereço de cobrança e o de entrega. Valores altos (> 300) correlacionam fortemente com fraude, pois o fraudador envia o produto para um endereço diferente do titular do cartão.

#### Dispositivo e Navegador — `DeviceType`, `DeviceInfo`, `id_31`
- **`DeviceType`**: dispositivos móveis apresentam taxa de fraude superior a desktops
- **`DeviceInfo`**: modelos específicos de dispositivo aparecem concentrados em fraudes (ex: dispositivos Android com firmware desatualizado)
- **`id_31`** (browser): navegadores obsoletos como `Chrome 62.0 for Android` foram identificados como padrão recorrente em fraudes digitais — fraudadores frequentemente usam emuladores ou dispositivos desatualizados

#### Features de Engenharia Vesta — `V1`–`V339`
Features proprietárias geradas pela Vesta Corporation (empresa que forneceu o dataset), representando contagens e métricas de comportamento do portador do cartão ao longo do tempo (histórico de chargebacks, frequência de transações, padrões de uso). As colunas `V1`–`V10` foram incluídas no baseline do EDA e se mostraram entre as mais importantes no ranking de feature importance do LightGBM.

---

### Pipeline de Produção

O modelo de produção utiliza um `sklearn.Pipeline` com dois estágios:

1. **`IEEEFeatureTransformer`**: pré-processamento customizado (encoding de categóricas, imputação, normalização de features específicas do dataset)
2. **`LGBMClassifier`**: classificador final com parâmetros otimizados

### Métricas Monitoradas

| Métrica | Descrição | Threshold de Alerta |
|---|---|---|
| **AUPRC** | Área sob a curva Precision-Recall — métrica primária para dados desbalanceados | — |
| **AUC-ROC** | Capacidade de separação entre classes | < 0.85 → degradação |
| **Recall** | Fraudes detectadas / total de fraudes reais | < 0.70 → retreinar |
| **PSI** | Population Stability Index — drift das features | > 0.2 → retreinar |

> **Por que AUPRC em vez de AUC?** Com apenas 2.65% de fraude, o AUC-ROC pode ser enganoso. Um modelo que erra sistematicamente nas fraudes ainda pode ter AUC alto por acertar os 97.35% legítimos. O AUPRC foca exclusivamente na performance na classe positiva (fraude).

---

## Arquitetura

```
┌──────────────────────────────────────────────────────────────────────┐
│  AIRFLOW (Orquestração)                                               │
│  ├── ml_fraud_pipeline   @daily   → transform → train                │
│  ├── drift_monitoring    @daily   → check_drift → validate           │
│  └── ragas_evaluation    @weekly  → run_ragas → validate_scores      │
└────────────────────┬─────────────────────────────────────────────────┘
                     │ HTTP (curl)
┌────────────────────▼─────────────────────────────────────────────────┐
│  ML-API (FastAPI :8000)                                               │
│  ├── /transform-dataset  → Delta Lake (RAW → GOLD)                   │
│  ├── /train              → MLflow (treino + registro)                │
│  ├── /fv/predict         → Feast (features) → LightGBM              │
│  ├── /drift/check        → Evidently → Prometheus                   │
│  ├── /evaluation/ragas   → RAGAS → Prometheus                        │
│  └── /agent/chat         → LangChain ReAct → Gemini                 │
└──┬──────────────┬────────────────┬────────────────┬──────────────────┘
   │              │                │                │
┌──▼──┐     ┌────▼────┐     ┌─────▼─────┐    ┌────▼────────┐
│MinIO│     │ MLflow  │     │   Feast   │    │  Postgres   │
│(S3) │     │:5000    │     │  :online  │    │  :5432      │
└─────┘     └─────────┘     └───────────┘    └─────────────┘
                                                     │
                              ┌──────────────────────▼──────┐
                              │  Prometheus :9090            │
                              │  Grafana    :3000            │
                              │  Loki       :3100            │
                              └─────────────────────────────┘
```

### Componentes e Motivações

#### MinIO (Object Storage S3-compatible)
Servidor de object storage compatível com a API S3 da AWS, rodando localmente.

Centraliza todos os artefatos do sistema:
- Dataset RAW e tabelas Gold (Delta Lake)
- Artefatos do MLflow (modelos serializados, parâmetros, métricas)
- Registry do Feast (metadados das feature views)

Permite usar a mesma interface S3 tanto em desenvolvimento local quanto em produção na AWS, sem mudança de código.

---

#### Delta Lake
Formato de armazenamento transacional open-source sobre Parquet, com suporte a ACID, versionamento e schema evolution.

O dataset de fraude é atualizado incrementalmente. O Delta Lake permite:
- **ACID transactions**: evita corrupção durante escrita concorrente
- **Time travel**: acesso a versões históricas para auditoria e retreinamento
- **Schema evolution**: adicionar features sem quebrar pipelines existentes

A camada Gold (`data/processed/fraud_table`) e os logs de inferência (`monitoring/inference_logs`) são armazenados em Delta Lake.

---

#### MLflow
Plataforma de MLOps para rastreamento de experimentos, registro de modelos e deployment.

- **Experiment Tracking**: cada treinamento registra parâmetros, métricas (AUC, AUPRC, F1), artefatos e código
- **Model Registry**: versionamento formal com metadados obrigatórios (`owner`, `git_sha`, `fairness_checked`, `risk_level`)
- **Model Loading**: o endpoint `/fv/predict` carrega sempre a versão `latest` do registry `Fraud-Detection-Pipeline-Production`

---

#### Apache Airflow 3
Plataforma de orquestração de workflows definidos como DAGs em Python.

- Garante execução **reprodutível e auditável** do pipeline
- Oferece **retry automático**, **alertas de falha** e histórico completo de execuções
- Substitui cron jobs frágeis por DAGs versionadas em Git

| DAG | Schedule | Função |
|---|---|---|
| `ml_fraud_pipeline` | `@daily` | Transforma dados RAW → GOLD e retreina o modelo |
| `drift_monitoring` | `@daily` | Detecta drift com Evidently, falha se > 50% |
| `ragas_evaluation` | `@weekly` | Avalia qualidade do RAG contra o golden set |

---

#### Feast (Feature Store)
Feature store open-source para armazenar, versionar e servir features de ML.

Resolve o **training-serving skew** — garante que as mesmas features usadas no treinamento sejam usadas na inferência:
- **Offline store** (PostgreSQL): features históricas com Point-in-Time Join
- **Online store** (SQLite): features em tempo real com baixa latência

---

#### Prometheus + Grafana + Loki
Stack de observabilidade open-source para monitoramento end-to-end:

- **Prometheus**: scrapa métricas de `/metrics` (latência, throughput, scores RAGAS, drift share)
- **Grafana**: dashboards visuais sobre saúde do modelo e da API
- **Loki + Promtail**: agregação de logs de todos os containers Docker

---

## Como Rodar Localmente

### Pré-requisitos

- Docker Desktop (ou Docker Engine + Docker Compose v2)
- 8 GB de RAM disponível
- Chave de API do Google Gemini ([obter aqui](https://aistudio.google.com/app/apikey))

### 1. Clone o repositório

```bash
git clone https://github.com/pedroLSoares/ml-platform-datathon.git
cd ml-platform-datathon
```

### 2. Configure as variáveis de ambiente

Crie o arquivo `.env` na raiz do projeto:

```env
GOOGLE_API_KEY=sua_chave_aqui
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-exp-03-07
AIRFLOW_UID=50000
```

### 3. Suba os serviços

```bash
# Inicializa o banco do Airflow (necessário apenas na primeira vez)
docker compose up airflow-init

# Sobe todos os serviços em background
docker compose up -d
```

> A primeira inicialização leva 3–5 minutos enquanto os containers baixam imagens e o Airflow migra o banco.

### 4. Verifique os serviços

| Serviço | URL | Credenciais |
|---|---|---|
| **ML API (Swagger)** | http://localhost:8000/docs | — |
| **Airflow UI** | http://localhost:8080 | admin / admin |
| **MLflow UI** | http://localhost:5000 | — |
| **MinIO Console** | http://localhost:9001 | admin / password123 |
| **Grafana** | http://localhost:3000 | admin / admin |
| **Prometheus** | http://localhost:9090 | — |

### 5. Execute o pipeline completo

A forma recomendada é disparar a DAG `ml_fraud_pipeline` diretamente pelo Airflow, que orquestra todas as etapas automaticamente:

1. Acesse o Airflow em **http://localhost:8080** (admin / admin)
2. Na lista de DAGs, localize **`ml_fraud_pipeline`**
3. Clique no botão ▶ **Trigger DAG** (canto direito da linha)
4. Acompanhe a execução no **Graph View** — as tasks `transform_data` → `train_and_log` devem ficar verdes

> A DAG está configurada com `schedule="@daily"` e `catchup=False`, portanto só executará automaticamente a partir do dia seguinte. Para rodar agora use o Trigger manual acima.

Se preferir acionar as etapas individualmente via API:

```bash
# 1. Transformar dados RAW → GOLD (executa em background, ~2 min)
curl -X POST http://localhost:8000/transform-dataset \
  -H "Content-Type: application/json" \
  -d '{"raw_path": "s3://fraud-lake/raw/train_transaction.csv", "gold_path": "data/processed/fraud_table", "limit": 50000}'

# 2. Treinar o modelo
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "lightgbm", "params": {"n_estimators": 120, "learning_rate": 0.05}, "data_version": "latest", "test_size": 0.2}'

# 3. Sincronizar features para o online store
curl -X POST http://localhost:8000/sync-dataset

# 4. Fazer uma predição online
curl -X POST "http://localhost:8000/fv/predict?transaction_id=2987004"
```

### 6. Testar o agente LLM

```bash
curl -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "analise a transação 2987004 e diga se há risco de fraude"}'
```

### 7. Parar os serviços

```bash
docker compose down        # para e preserva os dados
docker compose down -v     # para e remove todos os volumes (reset completo)
```

---

## Testes

```bash
# Instalar dependências de desenvolvimento
poetry install --with dev

# Rodar testes com relatório de cobertura (threshold: 80%)
ENVIRONMENT=test poetry run pytest tests/ --cov=src --cov-report=term-missing

# Lint + type check + security
poetry run ruff check src/ tests/
poetry run mypy src/ --ignore-missing-imports --no-error-summary
poetry run bandit -r src/ -c pyproject.toml -ll -q
```

---

## Estrutura do Projeto

```
.
├── src/
│   ├── agent/          # Agente ReAct, RAG pipeline, tools LangChain
│   ├── data/           # Lake store (Delta Lake) + gerador sintético
│   ├── features/       # Feature store (Feast) + transformações
│   ├── models/         # Treinamento (train.py) + inferência (predict.py)
│   ├── monitoring/     # Prometheus metrics, drift detection, telemetria LLM
│   ├── security/       # Guardrails input/output (Presidio)
│   └── serving/        # FastAPI app + handlers + DTOs
├── pipeline/           # DAGs do Airflow
├── evaluation/         # ragas_eval.py + llm_judge.py
├── tests/              # Testes unitários (cobertura ≥ 80%)
├── docs/               # Model Card, System Card, OWASP, Red Team, LGPD
├── data/
│   └── golden_set/     # 22 pares pergunta-resposta para avaliação do agente
├── notebooks/          # 01_eda.ipynb — análise exploratória
├── infra/              # Configs Prometheus, Grafana, Promtail
└── docker-compose.yaml
```

---

## Documentação

| Documento | Descrição |
|---|---|
| [Endpoints da API](docs/ENDPOINTS.md) | Referência completa de todos os endpoints REST com exemplos de request/response |
| [Model Card](docs/MODEL_CARD.md) | Ficha técnica do modelo LightGBM: dataset, features, métricas, limitações e análise de fairness |
| [System Card](docs/SYSTEM_CARD.md) | Visão arquitetural do sistema completo: componentes, fluxos de dados e decisões de design |
| [Mapeamento OWASP LLM](docs/OWASP_MAPPING.md) | Mapeamento das 10 ameaças do OWASP Top 10 for LLM Applications com mitigações implementadas |
| [Relatório Red Team](docs/RED_TEAM_REPORT.md) | 7 cenários adversariais testados (injeção de prompt, jailbreak, extração de PII, etc.) com resultados |
| [Plano LGPD](docs/LGPD_PLAN.md) | Plano de conformidade com a Lei Geral de Proteção de Dados: inventário de dados, base legal e controles |
