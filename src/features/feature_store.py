import logging
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any
from urllib.parse import quote_plus
import pandas as pd
from sqlalchemy import create_engine

from feast import (
    Entity, FeatureStore, FeatureView, Field, RepoConfig
)


def _patch_sqlite_timestamp_converters() -> None:
    """Garante compatibilidade com o conversor de timestamp do IPython.

    O IPython (instalado como dependência transitiva) registra um conversor
    'timestamp' no sqlite3 que usa fromisoformat, sobrescrevendo o conversor
    do Feast (fromtimestamp). Para resolver:
    - Adapter: datetime → ISO string (em vez de epoch int)
    - Converter: aceita tanto ISO string quanto epoch int (dados legados)
    """
    sqlite3.register_adapter(datetime, lambda v: v.replace(tzinfo=None).isoformat())
    sqlite3.register_converter(
        "timestamp",
        lambda val: (
            datetime.fromtimestamp(int(val))
            if val.isdigit()
            else datetime.fromisoformat(val.decode())
        ),
    )
try:
    from feast.infra.offline_stores.contrib.postgres_offline_store.postgres_source import (
        PostgreSQLSource,
    )
except ImportError:
    from feast import PostgreSQLSource  # type: ignore[attr-defined,no-redef]

logger = logging.getLogger(__name__)

S3_ENDPOINT = os.getenv("AWS_ENDPOINT_URL", "http://minio:9000")
BUCKET_NAME = "fraud-lake"
PROJECT_ROOT = Path(os.getcwd())
FS_ROOT = PROJECT_ROOT / "data" / "feature_store"
S3_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "admin")
S3_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "password123")
_IS_TEST = os.getenv("ENVIRONMENT") == "test"
REGISTRY_PATH = str(FS_ROOT / "registry.db") if _IS_TEST else "s3://fraud-lake/feature_store/registry.db"
ONLINE_STORE_PATH = os.getenv("FEAST_ONLINE_STORE_PATH", str(FS_ROOT / "online_store.db"))
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "feast-postgres")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "feast")
POSTGRES_USER = os.getenv("POSTGRES_USER", "feast")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "feast")
POSTGRES_SCHEMA = os.getenv("POSTGRES_SCHEMA", "public")


class FraudFeatureStore:
    def __init__(self):
        """Inicializa o repositório Feast local com registry e online store SQLite."""
        FS_ROOT.mkdir(parents=True, exist_ok=True)

        registry_config = (
            REGISTRY_PATH
            if _IS_TEST
            else {"path": REGISTRY_PATH, "cache_ttl_seconds": 600}
        )
        offline_store_config = (
            {"type": "file"}
            if _IS_TEST
            else {
                "type": "postgres",
                "host": POSTGRES_HOST,
                "port": POSTGRES_PORT,
                "database": POSTGRES_DB,
                "db_schema": POSTGRES_SCHEMA,
                "user": POSTGRES_USER,
                "password": POSTGRES_PASSWORD,
                "sslmode": "disable",
            }
        )
        online_store_config = {"type": "sqlite", "path": ONLINE_STORE_PATH}

        repo_config = RepoConfig(
            project="fraud_detection_platform",
            provider="local",
            registry=registry_config,
            offline_store=offline_store_config,
            online_store=online_store_config,
            repo_path=str(PROJECT_ROOT),
            entity_key_serialization_version=2,
        )
        self.store = FeatureStore(config=repo_config)

    @staticmethod
    def _postgres_sqlalchemy_url() -> str:
        user = quote_plus(POSTGRES_USER)
        password = quote_plus(POSTGRES_PASSWORD)
        return (
            f"postgresql+psycopg2://{user}:{password}"
            f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
        )


    def _ensure_parquet(self, file_path: str) -> str:
        """
        Verifica se o arquivo é CSV e converte para Parquet se necessário.
        Retorna o caminho do arquivo Parquet.
        """
        if file_path.lower().startswith("s3://"):
            return file_path
        path = Path(file_path)
        
        if not path.exists():
                logger.error(f"🚨 Arquivo não achado no disco: {path.absolute()}")
                raise FileNotFoundError(f"Caminho real {path.absolute()} está vazio!")
        if path.suffix.lower() == '.csv':
            parquet_path = path.with_suffix('.parquet')
            logger.info(f"🔄 Convertendo CSV para Parquet: {path.name} -> {parquet_path.name}")
            
            df = pd.read_csv(file_path)
            
            if 'event_timestamp' not in df.columns:
                df['event_timestamp'] = pd.to_datetime('2026-01-01').tz_localize('UTC')
            else:
                df['event_timestamp'] = pd.to_datetime(df['event_timestamp'])
                if df['event_timestamp'].dt.tz is None:
                    df['event_timestamp'] = df['event_timestamp'].dt.tz_localize('UTC')

            df.to_parquet(parquet_path, index=False)
            return str(parquet_path.absolute())
        
        return str(path.absolute())

    def _pandas_storage_options(self) -> Dict[str, Any]:
        """Opcoes de autenticacao para pandas acessar S3/MinIO."""
        storage_options = {
            "key": S3_ACCESS_KEY,
            "secret": S3_SECRET_KEY,
            "client_kwargs": {"endpoint_url": S3_ENDPOINT},
        }
        return storage_options

    @staticmethod
    def _normalize_table_name(name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", name).lower()

    def _load_source_to_postgres(self, source_path: str, feature_view_name: str) -> str:
        """Carrega uma fonte CSV/Parquet (local/S3) para tabela temporaria no Postgres."""
        try:
            read_kwargs: Dict[str, Any] = {}
            if source_path.startswith("s3://"):
                read_kwargs["storage_options"] = self._pandas_storage_options()

            if source_path.lower().endswith(".csv"):
                df = pd.read_csv(source_path, **read_kwargs)
            else:
                df = pd.read_parquet(source_path, **read_kwargs)

            if "event_timestamp" not in df.columns:
                raise ValueError("A fonte precisa conter a coluna 'event_timestamp' para o Feast.")

            df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)
            table_name = f"fv_{self._normalize_table_name(feature_view_name)}"
            logger.info("💾 Carregando %s linhas em Postgres (%s)...", len(df), table_name)
            engine = create_engine(self._postgres_sqlalchemy_url())
            try:
                df.to_sql(
                    table_name,
                    engine,
                    schema=POSTGRES_SCHEMA,
                    if_exists="replace",
                    index=False,
                    method="multi",
                    chunksize=10000,
                )
            finally:
                engine.dispose()
            return table_name
        except Exception as e:
            logger.error("❌ Falha ao carregar fonte no Postgres: %s", e, exc_info=True)
            raise

    def create_view_from_source(
        self, 
        name: str, 
        entities: List[Entity], 
        schema: List[Field], 
        file_path: str,
        online: bool = True
    ):
        """Atalho para registrar uma Feature View a partir de um arquivo fonte.

        Notes:
            Esta função delega para `register_feature_views`. O parâmetro
            `file_path` deve apontar para um CSV/Parquet acessível localmente
            no runtime do serviço.
        """
        self.register_feature_views(name, schema, file_path, entities, online)

    def register_feature_views(self, name, schema, path, entities,  online: bool = True):
        """Registra entities e uma FeatureView no Feast.

        Args:
            name: Nome da Feature View.
            schema: Lista de campos (`Field`) da view.
            path: Caminho para CSV/Parquet com `event_timestamp`.
            entities: Entidades Feast utilizadas como join key.
            online: Se True, habilita materialização para online store.

        Returns:
            bool: `True` quando o apply é concluído com sucesso.
        """
        # Garante compatibilidade de conversor antes de qualquer conexão SQLite
        _patch_sqlite_timestamp_converters()

        # Remove dados legados (epoch int) para forçar re-materialização em ISO
        sqlite_path = FS_ROOT / "online_store.db"
        if sqlite_path.exists():
            sqlite_path.unlink()
            logger.info("Online store removido para re-materialização com formato ISO")

        try:
            final_path = self._ensure_parquet(path)
            table_name = self._load_source_to_postgres(final_path, name)
            
            logger.info(f"\n📂 Fonte carregada em Postgres: {POSTGRES_SCHEMA}.{table_name}")
            source = PostgreSQLSource(
                name=f"{name}_source",
                query=f"SELECT * FROM {POSTGRES_SCHEMA}.{table_name}",  # nosec B608 - table_name sanitized by _normalize_table_name (alphanumeric only)
                timestamp_field="event_timestamp",
            )
            
            
            identity_fv = FeatureView(
                name=name,
                entities=entities,
                ttl=timedelta(days=365),
                schema=schema,
                source=source,
                online=online,
                tags={"environment": "production", "source": "minio"}
            )
            
            logger.info("\n🚀 Aplicando Feature Views...")
            self.store.apply(entities + [identity_fv])
            logger.info("   ✅ Feature Views registradas com sucesso!")

            logger.info("\n📋 Feature Views registradas:")
            fvs = self.store.list_feature_views()
            for fv in fvs:
                logger.info(f"   - {fv.name} ({len(fv.schema)} fields)")
            
            logger.info("\n✅ TUDO REGISTRADO COM SUCESSO!")
            logger.info("=" * 70)
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Erro: {e}", exc_info=True)
            raise e


    def get_online_features(self, view_name: str, transaction_id: int) -> Dict[str, Any]:
        """Busca features online de uma Feature View para uma transação.

        Args:
            view_name: Nome da view registrada no Feast.
            transaction_id: Valor da entidade `TransactionID`.

        Returns:
            Dict[str, Any]: Dicionário achatado com uma linha de features.
        """
        _patch_sqlite_timestamp_converters()
        try:
            # TODO: Validar se o transaction_id existe
            view = self.store.get_feature_view(view_name)
            feature_refs = [f"{view_name}:{f.name}" for f in view.features]
            
            entity_rows = [{"TransactionID": transaction_id}]
            
            response = self.store.get_online_features(
                features=feature_refs,
                entity_rows=entity_rows
            ).to_dict()


            flat_response = {k: v[0] for k, v in response.items()}
            flat_response.pop('event_timestamp', None)



            return flat_response

        except Exception as e:
            logger.exception(f"❌ Erro ao buscar features online para {view_name}: {e}")
            raise
        
    def get_historical_features(self, entity_df: pd.DataFrame, view_name: str) -> pd.DataFrame:
        """
        Recupera features para TREINAMENTO com Point-in-Time Join.
        
        Args:
            entity_df: DataFrame contendo as chaves (TransactionID) e 
                       o timestamp da ocorrência (event_timestamp).
            view_name: Nome da Feature View de onde buscar os dados.
        """
        try:
            view = self.store.get_feature_view(view_name)
            feature_refs = [f"{view_name}:{f.name}" for f in view.features]
            
            logger.info(f"📊 Buscando {len(feature_refs)} features históricas para treinamento...")

            job = self.store.get_historical_features(
                entity_df=entity_df,
                features=feature_refs
            )

            
            return job.to_df()

        except Exception as e:
            logger.error(f"❌ Erro ao recuperar features históricas: {e}")
            raise
    
    def materialize(self, start_date: "datetime | None" = None, days: int = 0):
        """Materializa features para o online store.

        Args:
            start_date: Data de início (UTC). Se None, usa base fixa de 2020-01-01
                        para cobrir qualquer dataset histórico.
            days: Alternativa a start_date: número de dias retroativos a partir de agora.
        """
        from datetime import timezone
        end_date = datetime.now(tz=timezone.utc)
        if start_date is not None:
            effective_start = start_date if start_date.tzinfo else start_date.replace(tzinfo=timezone.utc)
        elif days > 0:
            effective_start = end_date - timedelta(days=days)
        else:
            effective_start = datetime(2020, 1, 1, tzinfo=timezone.utc)
        logger.info(f"🚀 Materializando de {effective_start} até {end_date}")
        self.store.materialize(effective_start, end_date)

class _LazyFraudFeatureStore:
    """Proxy lazy: adia a inicialização do FraudFeatureStore para o primeiro acesso.

    Isso evita conexões com S3/PostgreSQL no import, permitindo que testes
    façam mock dos métodos sem precisar de infraestrutura real.
    """

    _instance: "FraudFeatureStore | None" = None

    def _get(self) -> "FraudFeatureStore":
        if self._instance is None:
            self._instance = FraudFeatureStore()
        return self._instance

    def __getattr__(self, name: str):
        return getattr(self._get(), name)


fs_manager = _LazyFraudFeatureStore()
