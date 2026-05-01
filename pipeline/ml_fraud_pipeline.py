import os
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_PATH = "/opt/airflow"

with DAG(
    dag_id="ml_fraud_pipeline",
    start_date=datetime(2026, 4, 1),
    schedule="@daily",
    catchup=False,
    tags=["ml", "fraud", "retraining"],
) as dag:

    transform = BashOperator(
        task_id="transform_data",
        bash_command=f"cd {PROJECT_PATH} && python -m src.pipelines.transform_dataset",
        env={**os.environ, "PYTHONPATH": PROJECT_PATH},
    )

    train = BashOperator(
        task_id="train_and_log",
        bash_command=f"cd {PROJECT_PATH} && python -m src.pipelines.train_and_log",
        env={**os.environ, "PYTHONPATH": PROJECT_PATH},
    )

    transform >> train