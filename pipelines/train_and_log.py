import logging
from datetime import datetime

from lightgbm import LGBMClassifier

from src.models.train import train_and_log


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    model_params = {
        "n_estimators": 120,
        "learning_rate": 0.05,
        "num_leaves": 64,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }
    run_name = f"Airflow_Train_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

    logger.info("Iniciando treino e log no MLflow via Airflow")
    run_id = train_and_log(
        target_col="isFraud",
        model_name=run_name,
        model_class=LGBMClassifier,
        model_params=model_params,
        data_path="data/processed/fraud_table",
        test_size=0.2,
        random_state=42,
        version_type="production",
    )
    logger.info("Treino finalizado com Run ID: %s", run_id)


if __name__ == "__main__":
    main()
