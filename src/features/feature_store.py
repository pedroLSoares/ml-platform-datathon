import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
from feast import (
    Entity,
    FeatureStore,
    FeatureView,
    Field,
    FileSource,
    RepoConfig,
)
from feast.data_source import DataSource
from feast.types import Float32, Int64, String, Bool

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(os.getcwd())
FS_ROOT = PROJECT_ROOT / "data" / "feature_store"
OFFLINE_PATH = PROJECT_ROOT / "data" / "processed" / "fraud_table.parquet"



class FraudFeatureStore:
    def __init__(self):
        """Inicializa a interface do Feast com caminhos absolutos para evitar erros de NoneType."""
        FS_ROOT.mkdir(parents=True, exist_ok=True)
        
        self.repo_config = RepoConfig(
            project="fraud_detection_platform",
            provider="local",
            registry=str(FS_ROOT / "registry.db"),
            online_store={"type": "sqlite", "path": str(FS_ROOT / "online_store.db")},
            repo=PROJECT_ROOT,
            entity_key_serialization_version=2
        )
        self.store = FeatureStore(config=self.repo_config)

    def _ensure_parquet(self, file_path: str) -> str:
        """
        Verifica se o arquivo é CSV e converte para Parquet se necessário.
        Retorna o caminho do arquivo Parquet.
        """
        path = Path(file_path)
        
        if path.suffix.lower() == '.csv':
            parquet_path = path.with_suffix('.parquet')
            logger.info(f"🔄 Convertendo CSV para Parquet: {path.name} -> {parquet_path.name}")
            
            # Lemos o CSV e salvamos como Parquet
            # Nota: Isso garante que o Feast consiga ler com alta performance
            df = pd.read_csv(file_path)
            
            # Adicionamos o timestamp se ele não existir (segurança para o Feast)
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
        file_path: Optional[str] = None,
        sql_query: Optional[str] = None,
        online: bool = True
    ):
        """
        Cria uma Feature View a partir de um arquivo Parquet ou futuramente uma Query SQL.
        """
        if file_path:
            final_path = self._ensure_parquet(file_path)
            source = FileSource(path=final_path, timestamp_field="event_timestamp")
        elif sql_query:
            raise NotImplementedError("Integração SQL ainda não implementada.")
        
        self.create_feature_view(
            name=name,
            entities=entities,
            schema=schema,
            source=source,
            online=online
        )
    
    def create_feature_view(self, name: str, entities: List[Entity], schema: List[Field], ttl_days: int = 365, source: DataSource = None, online: bool = True):
        self.store.apply(entities)

        fv = FeatureView(
            name=name,
            entities=entities,
            ttl=timedelta(days=ttl_days),
            schema=schema,
            online=online,
            source=source,
            tags={"team": "fraud-prevention", "criticality": "high"}
        )
        self.store.apply([fv])

    def get_historical_features(self, entity_df: pd.DataFrame) -> pd.DataFrame:
        """
        Recupera features para TREINAMENTO.
        O entity_df deve conter [TransactionID, event_timestamp].
        """
        return self.store.get_historical_features(
            entity_df=entity_df,
            features=[
                "fraud_main_view:TransactionAmt",
                "fraud_main_view:dist1",
                "fraud_main_view:id_31_encoded",
            ]
        ).to_df()

    def get_online_features(self, view_name: str, transaction_id: int) -> Dict[str, Any]:
        """
        Recupera TODAS as features de uma View dinamicamente.
        Não precisa de hardcoding de nomes de colunas.
        """
        try:
            # 1. Introspecção: Busca a definição da View no Registry
            # Isso garante que sempre buscaremos o que está registrado atualmente
            view = self.store.get_feature_view(view_name)

            
            # 2. Monta a lista de features no formato "view_name:feature_name"
            feature_refs = [f"{view_name}:{f.name}" for f in view.features]
            
            # 3. Busca no Online Store (SQLite/Redis)
            # Passamos a entidade como o "Join Key" definido na view
            entity_rows = [{"TransactionID": transaction_id}]
            
            response = self.store.get_online_features(
                features=feature_refs,
                entity_rows=entity_rows
            ).to_dict()

            # 4. "Flattening": O Feast retorna {"col": [val]}, 
            # transformamos em {"col": val} para facilitar o consumo da API
            flat_response = {k: v[0] for k, v in response.items()}
            
            # Removemos a chave do timestamp que o Feast adiciona automaticamente se não quisermos
            flat_response.pop('event_timestamp', None)

            return flat_response

        except Exception as e:
            logger.error(f"❌ Erro ao buscar features online para {view_name}: {e}")
            raise

    def materialize(self):
        """Sincroniza o Online Store com os dados mais recentes do Offline."""
        print(f"🚀 Iniciando materialização incremental até {datetime.now()}...")
        self.store.materialize_incremental(end_date=datetime.now())
        print("✅ Online Store atualizado.")

# Singleton para uso no projeto
fs_manager = FraudFeatureStore()