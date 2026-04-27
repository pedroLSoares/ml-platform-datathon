import os
from dotenv import load_dotenv
from deltalake.writer import write_deltalake
import logging

load_dotenv()


logger = logging.getLogger(__name__)
class LakeStore:
    def __init__(self, storage_path: str):
        """Configura cliente simples para persistência Delta Lake em S3/MinIO.

        Args:
            storage_path: Prefixo base do data lake (ex.: `s3://fraud-lake`).
        """
        raw_storage_options = {
            "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
            "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
            "AWS_ENDPOINT_URL": os.getenv("AWS_ENDPOINT_URL"),
            "AWS_REGION": os.getenv("AWS_REGION"),
            "AWS_ALLOW_HTTP": os.getenv("AWS_ALLOW_HTTP")
        }
        # deltalake exige dict[str, str]; valores None causam TypeError.
        self.storage_options = {
            key: value for key, value in raw_storage_options.items() if value is not None
        }
        self.storage_path = storage_path

    def save(self, df, path: str, mode: str, schema_mode: str = "merge"):
        """Salva DataFrame em formato Delta no caminho informado.

        Args:
            df: DataFrame a ser persistido.
            path: Caminho relativo dentro de `storage_path`.
            mode: Modo de escrita do Delta (`append`, `overwrite`, etc.).
            schema_mode: Estratégia para compatibilidade de schema.
        """
        try:
            target_path = path
            write_kwargs = {
                "mode": mode,
                "schema_mode": schema_mode,
            }
            # Para caminhos locais não passamos storage_options.
            if target_path.startswith("s3://") and self.storage_options:
                write_kwargs["storage_options"] = self.storage_options
                target_path = f"{self.storage_path}/{path}"

            write_deltalake(
                target_path,
                df,
                **write_kwargs
            )
        except Exception as e:
            logger.exception(f"Erro ao salvar dados no Lake Store: {str(e)}")
            raise e

lake_store = LakeStore(
    storage_path="s3://fraud-lake"
)