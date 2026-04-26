import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

from feast import (
    Entity, FeatureStore, FeatureView, Field, FileSource, RepoConfig
)

logger = logging.getLogger(__name__)

S3_ENDPOINT = os.getenv("AWS_ENDPOINT_URL", "http://minio:9000")
BUCKET_NAME = "fraud-lake"
PROJECT_ROOT = Path(os.getcwd())
FS_ROOT = PROJECT_ROOT / "data" / "feature_store"


class FraudFeatureStore:
    def __init__(self):
        """Inicializa o repositório Feast local com registry e online store SQLite."""
        FS_ROOT.mkdir(parents=True, exist_ok=True)
        
        repo_config = RepoConfig(
            project="fraud_detection_platform",
            provider="local",
            registry=str(FS_ROOT / "registry.db"),
            offline_store={"type": "file"},
            online_store={"type": "sqlite", "path": str(FS_ROOT / "online_store.db")},
            repo_path=str(PROJECT_ROOT),
            entity_key_serialization_version=2
            
        )
        self.store = FeatureStore(config=repo_config)


    def _ensure_parquet(self, file_path: str) -> str:
        """
        Verifica se o arquivo é CSV e converte para Parquet se necessário.
        Retorna o caminho do arquivo Parquet.
        """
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
        self.register_feature_views(schema, "train_identity.parquet", entities, online)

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
        
        try:
            final_path = self._ensure_parquet(path)
            
            logger.info(f"\n📂 Fonte de dados: {final_path}")

            source = FileSource(
                path=final_path,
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
            
            logger.info(f"\n🚀 Aplicando Feature Views...")
            self.store.apply(entities + [identity_fv])
            logger.info(f"   ✅ Feature Views registradas com sucesso!")

            logger.info(f"\n📋 Feature Views registradas:")
            fvs = self.store.list_feature_views()
            for fv in fvs:
                logger.info(f"   - {fv.name} ({len(fv.schema)} fields)")
            
            logger.info(f"\n✅ TUDO REGISTRADO COM SUCESSO!")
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
        try:
            # TODO: Validar se o transaction_id existe
            view = self.store.get_feature_view(view_name)
            feature_refs = [f"{view_name}:{f.name}" for f in view.features]
            
            entity_rows = [{"TransactionID": transaction_id}]
            
            response = self.store.get_online_features(
                features=feature_refs,
                entity_rows=entity_rows
            ).to_dict()


            logger.info(f"🔍 Features online para TransactionID={transaction_id}: {response}")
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
    
    def materialize(self, days: int = 30):
        """Materializa features para o online store em janela retroativa.

        Args:
            days: Quantidade de dias para trás a partir de agora.
        """
        start_date = datetime.now() - timedelta(days=days)
        end_date = datetime.now()
        logger.info(f"🚀 Materializando de {start_date} até {end_date}")
        self.store.materialize(start_date, end_date)

fs_manager = FraudFeatureStore()