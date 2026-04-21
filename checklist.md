🚀 MLE Project Checklist: Detecção de Fraude
📦 1. Data Management (A Fundação)
O objetivo aqui é garantir que o dado seja rastreável, íntegro e seguro (compliance).

- [x] Dados Sintéticos (Dev): Script generator.py para criar volumetria e simular comportamento de fraude sem usar dados reais.

- [x] Delta Lake (Storage): Persistência em formato Delta (Parquet + Transaction Log) para garantir transações ACID e Time Travel.

- [x] Versionamento com DVC: Criação de arquivos .dvc para vincular o estado da pasta data/raw ao commit do Git.

- [ ] Data Validation (Gold Layer): Implementar um check de schema (pode ser via deltalake ou pandera) para evitar que colunas novas quebrem o treino.

🧠 2. Model Engineering (O Motor)
Transformar dados brutos em inteligência, lidando com os desafios clássicos de fraude.

- [x] Tratamento de Desbalanceamento: Implementação do scale_pos_weight no LightGBM ou técnica similar.

- [ ] Feature Scaling: Uso de RobustScaler (adequado para outliers) integrado ao fluxo de treino.

- [ ] Cross-Validation (Time-Series): Implementar um TimeSeriesSplit para garantir que o modelo não está "prevendo o passado com dados do futuro".

- [ ] Hyperparameter Tuning: Criar um script de busca (ex: Optuna ou GridSearch) e logar cada tentativa como uma run filha no MLflow.

🏛️ 3. MLOps & Governança (O Cérebro)
Garantir que o projeto seja reprodutível e que o ciclo de vida do modelo seja controlado.

- [x] Experiment Tracking (MLflow): Log centralizado de parâmetros, métricas de performance e tags de identificação.

- [ ] Model Registry: Registro do modelo com versionamento (v1, v2) e controle de estágios (Staging, Production).

- [ ] Linhagem de Artefatos: Garantir que o scaler.joblib seja logado junto com o modelo na mesma Run do MLflow.

- [ ] Assinatura do Modelo: Implementação de Model Signature para definir exatamente quais tipos de dados o modelo aceita.

🔌 4. Model Serving (A Entrega)
Colocar o modelo para trabalhar em "tempo real".

- [x] API FastAPI: Criação do endpoint /predict para receber o JSON de transação.

- [ ] Preprocessor Gateway: A API deve carregar o Scaler do MLflow e aplicá-lo ao dado de entrada antes de chamar o modelo.

- [x] Data Validation (Pydantic): Validar o payload de entrada na API para garantir que nenhum campo obrigatório esteja faltando.

- [ ] Model Downloader: Lógica para a API baixar sempre a versão Production do Registry ao iniciar.

📊 5. Avaliação & Negócio (O Valor)
Provar que o modelo realmente resolve o problema de fraude.

- [ ] Métricas de Performance: Foco total em AUPRC, F1-Score e Recall (Acurácia é métrica de vaidade aqui).

- [ ] Análise de Erro (Confusion Matrix): Gerar e logar o gráfico da matriz de confusão como artefato no MLflow.

- [ ] Business Impact: Cálculo estimado de quanto dinheiro a fraude detectada (True Positives) está salvando.

📝 6. Documentação & Entrega Final
- [ ] README "Pro": Arquitetura do projeto, diagrama de dados e guia de como rodar o dvc pull.

- [ ] Requirement/Environment: pyproject.toml (Poetry) 100% atualizado e sem conflitos.

- [ ] Dockerization (Diferencial): Criar o Dockerfile para a API de predição ser agnóstica ao ambiente.