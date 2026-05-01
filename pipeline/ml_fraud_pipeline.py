from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

# Definimos o caminho base para facilitar a manutenção
PROJECT_PATH = "/opt/airflow"

with DAG(
    dag_id="ml_fraud_pipeline",
    start_date=datetime(2026, 4, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["ml", "fraud", "retraining"],
) as dag:

    # Task de Transformação
    transform = BashOperator(
        task_id="transform_data",
        bash_command=f"cd {PROJECT_PATH} && python -m src.pipelines.transform_dataset",
        env={**{"PYTHONPATH": PROJECT_PATH}} # Garante que o src seja visível
    )

    # Task de Treino
    train = BashOperator(
        task_id="train_and_log",
        bash_command=f"cd {PROJECT_PATH} && python -m src.pipelines.train_and_log",
        env={**{"PYTHONPATH": PROJECT_PATH}}
    )

    transform >> train