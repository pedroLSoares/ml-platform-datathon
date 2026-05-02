import logging

from src.data.transform_dataset import build_gold_table


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    raw_s3_path = "s3://fraud-lake/raw/train_transaction.csv"
    gold_path = "data/processed/fraud_table"
    limit = 50000

    logger.info("Iniciando transformação para camada Gold via Airflow")
    build_gold_table(raw_s3_path=raw_s3_path, gold_path=gold_path, limit=limit)
    logger.info("Transformação finalizada com sucesso")


if __name__ == "__main__":
    main()
