# ML Platform Datathon

Plataforma de Machine Learning para detecção de fraudes com pipeline MLOps completa.

## 🚀 Funcionalidades

- **Geração de Dados Sintéticos**: Criação de datasets de transações fraudulentas
- **Treinamento de Modelos**: Pipeline de ML com LightGBM e tracking via MLflow
- **Feature Store**: Gerenciamento de features com Feast
- **Serviço de Inferência**: API FastAPI para predições em tempo real
- **Monitoramento**: Métricas e alertas com Prometheus
- **Validação de Dados**: Análise de qualidade e drift com Evidently

## 🛠️ Tecnologias

- **Python 3.12**
- **Poetry** para gerenciamento de dependências
- **MLflow** para experiment tracking
- **Feast** para feature store
- **FastAPI** para APIs
- **DVC** para versionamento de dados
- **Docker** para containerização
- **GitHub Actions** para CI/CD

## 📋 Pré-requisitos

- Python 3.12+
- Poetry
- Docker (opcional)

## 🚀 Instalação

1. **Clone o repositório:**
   ```bash
   git clone <repository-url>
   cd ml-platform-datathon
   ```

2. **Instale as dependências:**
   ```bash
   make install-dev
   ```

3. **Ative o ambiente virtual:**
   ```bash
   poetry shell
   ```

## 🏃‍♂️ Uso

### Comandos Rápidos

```bash
# Ver todos os comandos disponíveis
make help

# Executar todos os checks de qualidade
make quality

# Gerar dados sintéticos
make data-gen

# Treinar modelo
make train

# Executar exemplo do Feast
make feast-example

# Servir modelo
make serve
```

### Pipeline Completa

1. **Geração de dados:**
   ```bash
   poetry run python -m src.data.generator
   ```

2. **Treinamento:**
   ```bash
   poetry run python -m src.models.train
   ```

3. **Serviço:**
   ```bash
   poetry run python -m src.serving.app
   ```

## 🐳 Docker

### Build e execução:

```bash
# Build
make docker-build

# Run
make docker-run
```

## 🔧 Desenvolvimento

### Quality Gates

O projeto inclui verificações automáticas de qualidade:

- **Linting**: `flake8`
- **Formatação**: `black` + `isort`
- **Type checking**: `mypy`
- **Testes**: `pytest` com cobertura
- **CI/CD**: GitHub Actions

### Executar checks localmente:

```bash
# Todos os checks
make quality

# Individualmente
make lint
make format-check
make type-check
make test
```

### Formatação automática:

```bash
make format
```

## 📊 CI/CD Pipeline

A pipeline do GitHub Actions executa:

1. **Quality Gate**: Linting, formatação, type checking, testes
2. **Training Test**: Validação do pipeline de treinamento
3. **Deploy**: Build e teste de container (apenas em main/master)

### Triggers:
- Pull requests para `master` ou `main`
- Push para `master` ou `main`

## 📁 Estrutura do Projeto

```
├── src/
│   ├── data/           # Geração e processamento de dados
│   ├── models/         # Treinamento e avaliação
│   ├── features/       # Feature engineering e Feast
│   ├── serving/        # API de inferência
│   └── monitoring/     # Métricas e alertas
├── tests/              # Testes unitários e integração
├── feast_repo/         # Configuração do Feast
├── configs/            # Configurações
├── data/               # Dados (gerenciados por DVC)
├── models/             # Artefatos de modelos
├── mlruns/             # Experimentos MLflow
├── notebooks/          # Notebooks exploratórios
└── .github/workflows/  # CI/CD
```

