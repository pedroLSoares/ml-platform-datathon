# Model Card — Fraud Detection Pipeline

> Referência: Mitchell et al. (2019) — *Model Cards for Model Reporting*. FAT* Conference.

---

## Informações Gerais

| Campo | Valor |
|---|---|
| **Nome** | Fraud-Detection-Pipeline |
| **Versão** | Gerenciada pelo MLflow Model Registry |
| **Tipo** | Classificação binária supervisionada |
| **Framework** | LightGBM 4.x + scikit-learn Pipeline |
| **Owner** | pedrohenrique.levada@gmail.com |
| **Risk Level** | high |
| **Fairness Checked** | Sim (ver seção abaixo) |
| **Data de Criação** | 2026-05-01 |

---

## Descrição do Modelo

Pipeline de detecção de fraude em transações financeiras baseado no dataset IEEE-CIS Fraud Detection. O modelo é composto por dois estágios encadeados via `sklearn.Pipeline`:

1. **`IEEEFeatureTransformer`**: pré-processamento das features brutas (encoding categórico, imputação de nulos, cast para float32)
2. **`LGBMClassifier`**: classificador gradient boosting treinado na distribuição de transações IEEE-CIS

A predição é uma **probabilidade de fraude** (`predict_proba[:, 1]`), com threshold padrão de 0.5 para classificação binária.

---

## Dataset de Treinamento

| Campo | Detalhe |
|---|---|
| **Fonte** | IEEE-CIS Fraud Detection Dataset (Kaggle) |
| **Versão** | Rastreada via DVC (`data/raw/train_transaction.csv.dvc`) |
| **Volume** | Até 590.540 transações (configurável via `--limit`) |
| **Período** | Dados históricos anonimizados de sistema de e-commerce |
| **Proporção de fraude** | ~3,5% (dataset altamente desbalanceado) |
| **Split** | 80% treino / 20% teste, estratificado por `isFraud` |

### Grupos de features utilizadas

| Grupo | Colunas | Descrição |
|---|---|---|
| Transação | `TransactionAmt`, `TransactionDT`, `ProductCD` | Valor, tempo e tipo de produto |
| Cartão | `card1`–`card6` | Identificadores do cartão (mascarados) |
| Endereço | `addr1`, `addr2` | Região do comprador e do destinatário |
| Distância | `dist1`, `dist2` | Distância entre endereços de cobrança e envio |
| Email | `P_emaildomain`, `R_emaildomain` | Domínio do comprador e do destinatário |
| Contagem | `C1`–`C14` | Counts históricos por entidade |
| Tempo | `D1`–`D15` | Timedeltas entre eventos |
| Verificação | `M1`–`M9` | Match flags (endereço, nome, CVV, email) |
| Vova | `V1`–`V339` | Features Vova (engenharia de features da Vesta) |
| Dispositivo | `DeviceType`, `DeviceInfo` | Tipo e modelo do dispositivo |
| Identidade | `id_01`–`id_38` | Atributos de identidade digital |

**Features excluídas do treinamento**: `TransactionID`, `isFraud` (target), `event_timestamp`

---

## Métricas de Performance

Avaliadas no conjunto de teste (20% holdout, estratificado):

| Métrica | Descrição | Referência |
|---|---|---|
| **AUC-ROC** | Área sob a curva ROC | Logada no MLflow (`auc`) |
| **AUPRC** | Área sob a curva Precision-Recall | Logada no MLflow (`auprc`) — **métrica primária** para dados desbalanceados |
| **F1-Score** | Harmônica de precision e recall | Logada no MLflow (`f1`) |
| **Precision** | Taxa de acerto nas predições positivas | Logada no MLflow (`precision`) |
| **Recall** | Taxa de captura das fraudes reais | Logada no MLflow (`recall`) |

> **Por que AUPRC é a métrica primária**: com apenas ~3,5% de fraudes, a AUC-ROC pode ser enganosamente alta mesmo com baixo recall. O AUPRC captura melhor a performance em classes desbalanceadas.

**Thresholds de alerta para drift/degradação** (configurados em `src/monitoring/online_drift.py`):
- `drift_share > 0.30` → alerta de degradação severa
- PSI > 0.1 → warning; PSI > 0.2 → trigger de retreinamento

---

## Impacto de Negócio e ROI

### Contexto de Custo Assimétrico

A detecção de fraude opera com custos fundamentalmente assimétricos:

| Tipo de erro | Consequência 
|---|---|---|
| **Falso negativo** (fraude não detectada) | Prejuízo financeiro direto ao emissor/lojista + custo de chargeback + dano reputacional |
| **Falso positivo** (legítima bloqueada) | Fricção com cliente, possível abandono de compra |

Razão de custo FN/FP estimada: **≈ 26×** — justifica diretamente o `scale_pos_weight=36` e a priorização de Recall sobre Precision.

### Segmentação de Risco por Produto (dados do EDA)

| Segmento | Taxa de Fraude | Impacto |
|---|---|---|
| ProductCD = C (Digital/Cloud) | **10.4%** (4× a média) | Maior concentração de perdas; ticket médio fraudulento 34% acima do legítimo |
| ProductCD = H (Hotel) | ~2.3% | Frequente em Friendly Fraud; alto volume de chargebacks |
| ProductCD = W (Web) | ~1.8% | Frequente em Friendly Fraud |
| Cartão de crédito vs. débito | Crédito **5× mais arriscado** | Maior exposição em produtos de alto valor |
| Dispositivo mobile vs. desktop | Mobile **2× mais arriscado** | Indica uso de dispositivos emulados/desatualizados |

### KPIs de Produção

| KPI | Threshold mínimo | Alerta |
|---|---|---|
| **Recall** (taxa de detecção de fraude) | ≥ 70% | < 0.70 → retreinamento obrigatório |
| **False Positive Rate** | ≤ 5% das transações legítimas | > 5% → impacto na experiência do cliente |
| **Latência de inferência** | ≤ 500ms (p99) | > 1s → risco de timeout em checkout |
| **Disponibilidade da API** | ≥ 99.5% | Monitorado via Prometheus + Grafana |


> Estes valores são estimativas baseadas na distribuição do dataset IEEE-CIS. Valores reais dependem do volume de transações da instituição financeira cliente.

---

## Lineage e Reprodutibilidade

| Campo | Rastreabilidade |
|---|---|
| Código | Git SHA logado como tag MLflow (`git_sha`) |
| Dados | Versão Delta Lake logada como tag MLflow (`training_data_version`) |
| Hiperparâmetros | Logados via `mlflow.log_params()` |
| Ambiente | `mlflow.sklearn.log_model()` com `signature` inferida |
| Reprodução | `poetry install` + `dvc pull` + `python -m src.models.train` |

---

## Limitações Conhecidas

1. **Dataset histórico**: o modelo foi treinado em dados de um período específico; transações fora da distribuição histórica podem ter performance degradada.
2. **Features anonimizadas**: as features V1–V339 são transformações proprietárias da Vesta Corporation sem semântica explícita — interpretabilidade é limitada para essas features.
3. **Threshold fixo**: o threshold padrão de 0.5 pode não ser ótimo para diferentes custos de falsos positivos vs. falsos negativos.
4. **Ausência de retraining automático completo**: o pipeline Airflow aciona retreinamento diário, mas a promoção para produção requer aprovação manual.

---

## Análise de Fairness

### Atributos Sensíveis Identificados

O dataset IEEE-CIS não contém atributos demográficos explícitos (raça, gênero, idade). Os atributos de risco potencial são:

| Atributo | Risco | Mitigação |
|---|---|---|
| `addr1`/`addr2` (região geográfica) | Possível proxy para perfil socioeconômico | Monitorado via drift por segmento |
| `P_emaildomain`/`R_emaildomain` | Pode correlacionar com origem cultural | Auditado via análise de feature importance |
| `card4`/`card6` (tipo/rede do cartão) | Pode correlacionar com poder aquisitivo | Monitorado em relatórios Evidently |

### Conclusão

Nenhum atributo demográfico protegido identificado diretamente no dataset. O modelo é considerado **de baixo risco de viés demográfico direto**, mas monitoramento contínuo por segmento de `addr1` e `R_emaildomain` é recomendado.

---

## Governança e Aprovação

| Versão | Tipo | Aprovação necessária |
|---|---|---|
| `preview` | Teste/validação | Automática (CI/CD) |
| `production` | Produção | Manual (human-in-the-loop) |

O fluxo de promoção utiliza o MLflow Model Registry. Versões `production` são registradas como `Fraud-Detection-Pipeline-Production`.
