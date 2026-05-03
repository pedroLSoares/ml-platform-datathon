import os
from datetime import datetime
from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

ML_API_URL = os.environ.get("ML_API_URL", "http://ml-api:8000")

# Helpers para parsing de JSON via Bash
GET_VERSION_CMD = (
    f"curl -sf {ML_API_URL}/datasets/versions | "
    "python3 -c \"import sys, json; print(json.load(sys.stdin)[0]['version'])\""
)

TRANSFORM_PAYLOAD = (
    '{"raw_path": "s3://fraud-lake/raw/train_transaction.csv",'
    ' "gold_path": "data/processed/fraud_table",'
    ' "limit": 5000}'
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

    # Task 1: Captura a versão atual antes de começar
    get_version_before = BashOperator(
        task_id="get_initial_version",
        bash_command=GET_VERSION_CMD,
        do_xcom_push=True,
    )

    # Task 2: Dispara transformação e aguarda nova versão
    transform = BashOperator(
        task_id="transform_and_wait",
        bash_command=f"""
set -e
OLD_VERSION="{{{{ task_instance.xcom_pull(task_ids='get_initial_version') }}}}"
echo ">>> Versão atual detectada: $OLD_VERSION"

echo ">>> Acionando /transform-dataset..."
curl -sf -X POST "{ML_API_URL}/transform-dataset" \\
  -H "Content-Type: application/json" \\
  -d '{TRANSFORM_PAYLOAD}'
echo ""

echo ">>> Aguardando nova versão no Delta Lake (max 30 min)..."
MAX=1800
WAITED=0
INTERVAL=30

while [ "$WAITED" -lt "$MAX" ]; do
  CURRENT_VERSION=$({GET_VERSION_CMD})
  
  if [ "$CURRENT_VERSION" != "$OLD_VERSION" ]; then
    echo ">>> Sucesso! Nova versão detectada: $CURRENT_VERSION (Anterior: $OLD_VERSION)"
    exit 0
  fi
  
  echo "... ainda na versão $OLD_VERSION (Aguardando ${{WAITED}}s)"
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
done

echo ">>> TIMEOUT: A versão do dataset não mudou após $MAX segundos!" && exit 1
""",
    )

    # Task 3: Treino
    train = BashOperator(
        task_id="train_and_log",
        bash_command=f"""
set -e
echo ">>> Iniciando treino com a nova versão disponível..."
curl -sf -X POST "{ML_API_URL}/train" \\
  -H "Content-Type: application/json" \\
  -d '{TRAIN_PAYLOAD}'
""",
    )

    get_version_before >> transform >> train