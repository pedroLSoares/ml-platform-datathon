import os
from deltalake import DeltaTable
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
        env = os.getenv("ENVIRONMENT", "production").lower()
        raw_storage_options = {
            "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
            "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
            "AWS_ENDPOINT_URL": os.getenv("AWS_ENDPOINT_URL"),
            "AWS_REGION": os.getenv("AWS_REGION"),
            "AWS_ALLOW_HTTP": os.getenv("AWS_ALLOW_HTTP")
        }
        self.storage_options = {
            key: value for key, value in raw_storage_options.items() if value is not None
        } if env != "test" else None

        self.storage_path = "" if env == "test" else storage_path
        logger.info(f"Storage path: {self.storage_path}")

    def _build_path(self, path: str) -> str:
        """Constrói caminho completo para leitura/escrita, considerando ambiente de teste."""
        if self.storage_path:
            return f"{self.storage_path}/{path}"
        return path

    def get_df(self, path: str, data_version: str = "latest"):
        final_path = self._build_path(path)
        dt = None
        if(data_version != "latest" and data_version is not None):
            dt = DeltaTable(final_path, version=int(data_version))
        else:
            dt = DeltaTable(final_path)
        version = dt.version()
        return dt.to_pandas(), version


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
            target_path = self._build_path(path)
            logger.info(f"Salvando DataFrame no Lake Store: {"aws storage" if target_path.startswith("s3") else "local storage"} | Mode: {mode} | Schema Mode: {schema_mode}")

            write_deltalake(  # type: ignore[call-overload]
                target_path,
                data=df,
                mode=mode,
                schema_mode=schema_mode,
                storage_options=self.storage_options
            )
        except Exception as e:
            logger.exception(f"Erro ao salvar dados no Lake Store: {str(e)}")
            raise e
        
    def get_data(self, path: str):
        """Recupera dados do Lake Store como DataFrame e versão do Delta."""
        try:
            final_path = self._build_path(path)
            logger.info(f"Recuperando dados do Lake Store: {final_path}")
            dt = DeltaTable(final_path)
            version = dt.version()
            df = dt.to_pandas()
            return df, version
        except Exception as e:
            logger.exception(f"Erro ao recuperar dados do Lake Store: {str(e)}")
            raise e

    def get_dataset_versions(self):
        final_path = self._build_path("data/processed/fraud_table")
        history = DeltaTable(final_path).history()
        return [
        {
            "timestamp": h["timestamp"], 
            "version": h["version"]
        } 
        for h in history
    ]

lake_store = LakeStore(
    storage_path="s3://fraud-lake"
)
