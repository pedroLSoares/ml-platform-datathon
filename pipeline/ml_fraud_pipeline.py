import os
from datetime import datetime

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

ML_API_URL = os.environ.get("ML_API_URL", "http://ml-api:8000")

# Filesystem compartilhado: .:/app (ml-api) == .:/opt/airflow/src (airflow)
# Usado como sinal de conclusão da transformação assíncrona.
GOLD_PARQUET = "/opt/airflow/src/data/gold/fraud_master.parquet"

TRANSFORM_PAYLOAD = (
    '{"raw_path": "s3://fraud-lake/raw/train_transaction.csv",'
    ' "gold_path": "data/processed/fraud_table",'
    ' "limit": 50000}'
)

TRAIN_PAYLOAD = (
    '{"model_type": "lightgbm",'
    ' "params": {"n_estimators": 120, "learning_rate": 0.05,'
    '             "num_leaves": 64, "class_weight": "balanced",'
    '             "random_state": 42, "n_jobs": -1},'
    ' "data_version": "latest",'
    ' "test_size": 0.2}'
)

with DAG(
    dag_id="ml_fraud_pipeline",
    start_date=datetime(2026, 4, 1),
    schedule="@daily",
    catchup=False,
    tags=["ml", "fraud", "retraining"],
) as dag:

    transform = BashOperator(
        task_id="transform_data",
        bash_command=f"""
set -e

# Remove artefato anterior para que o polling detecte a nova execução
rm -f {GOLD_PARQUET}

echo ">>> Acionando /transform-dataset na ml-api..."
curl -sf -X POST "{ML_API_URL}/transform-dataset" \\
  -H "Content-Type: application/json" \\
  -d '{TRANSFORM_PAYLOAD}'
echo ""

# Aguarda o artefato gold ser criado pelo endpoint assíncrono
echo ">>> Aguardando conclusão (max 30 min)..."
MAX=1800
WAITED=0
INTERVAL=20
while [ "$WAITED" -lt "$MAX" ]; do
  if [ -f "{GOLD_PARQUET}" ]; then
    echo ">>> Transformação concluída após ${{WAITED}}s."
    exit 0
  fi
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
done
echo ">>> TIMEOUT aguardando transformação!" && exit 1
""",
    )

    train = BashOperator(
        task_id="train_and_log",
        bash_command=f"""
set -e
echo ">>> Acionando /train na ml-api..."
curl -sf -X POST "{ML_API_URL}/train" \\
  -H "Content-Type: application/json" \\
  -d '{TRAIN_PAYLOAD}'
echo ""
echo ">>> Treino acionado com sucesso (executa em background na ml-api)."
""",
    )

    transform >> train
