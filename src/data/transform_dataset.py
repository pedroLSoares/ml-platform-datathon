import os
import logging
import pandas as pd
from datetime import datetime, timedelta
from deltalake.writer import write_deltalake
from src.features.feature_store import fs_manager
from src.features.feature_engineering import IEEEFeatureTransformer
from feast import Entity, Field
from feast.types import Float32, Int64, String

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def add_event_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara o timestamp para o Point-in-Time Join do Feast."""
    base_date = datetime(2026, 1, 1).replace(tzinfo=None)
    df['event_timestamp'] = df['TransactionDT'].apply(lambda x: base_date + timedelta(seconds=x))
    df['event_timestamp'] = pd.to_datetime(df['event_timestamp']).dt.tz_localize('UTC')
    return df

def build_gold_table(raw_transaction_path: str, gold_path: str, limit: int = 50000):
    """
    Fluxo de Composição:
    1. Lê apenas as transações (RAW).
    2. Enriquece consultando a 'identity_view' (já registrada no Feast).
    3. Processa e salva a Tabela Gold e a Master View.
    """
    try:
        # 1. LEITURA DO DATASET PRINCIPAL
        logger.info(f"📖 Lendo transações de: {raw_transaction_path}")
        df_trans = pd.read_csv(raw_transaction_path, nrows=limit)
        df_trans = add_event_timestamp(df_trans)

        

        # 2. ENRIQUECIMENTO VIA FEATURE STORE (O "Pulo do Gato")
        # Criamos o Entity DataFrame (a base para o join)
        entity_df = df_trans[["TransactionID", "event_timestamp"]]
        
        logger.info("🔗 Consultando 'identity_view' para enriquecer transações...")
        # O Feast busca os dados de identidade que já foram registrados/materializados
        # Note: 'identity_view' deve ter sido criada anteriormente (via API ou script de carga)
        enriched_features = fs_manager.store.get_historical_features(
            entity_df=entity_df,
            features=[
                "identity_view:id_31", 
                "identity_view:DeviceInfo",
                "identity_view:DeviceType"
            ]
        ).to_df()

        # Merge local para consolidar o dataset
        df_final = df_trans.merge(enriched_features, on=["TransactionID", "event_timestamp"], how="left")

        # 3. TRANSFORMAÇÃO PARA FORMATO NUMÉRICO
        logger.info("🧪 Aplicando IEEEFeatureTransformer...")
        transformer = IEEEFeatureTransformer()
        df_gold = transformer.fit_transform(df_final)
       
        print(f"Sample: {df_gold.head()}")
        df_gold = df_gold.reset_index(drop=True)

        # 4. PERSISTÊNCIA NA CAMADA GOLD (DELTA LAKE)
        logger.info(f"💾 Salvando Tabela Gold em: {gold_path}")
        write_deltalake(
            gold_path, 
            df_gold, 
            mode="overwrite", 
            schema_mode="overwrite"
        )
        
        # Snapshot Parquet para a Master View
        master_parquet = os.path.abspath("data/processed/fraud_master.parquet")
        df_gold.to_parquet(master_parquet, index=False)

        # 5. REGISTRO DA MASTER VIEW (A "Bala de Prata" para a API)
        exclude_cols = ["TransactionID", "isFraud", "event_timestamp"]
        
        # Mapa para converter strings de tipo em objetos de tipo do Feast
        TYPE_MAP = {
            "float32": Float32,
            "int64": Int64,
            "string": String
        }

        dynamic_schema = []
        for col in df_gold.columns:
            if col not in exclude_cols:
                col_dtype = str(df_gold[col].dtype)
                
                # Definimos a string do tipo
                if "float" in col_dtype:
                    feast_dtype_str = "float32"
                elif "int" in col_dtype or "bool" in col_dtype:
                    feast_dtype_str = "int64"
                else:
                    feast_dtype_str = "string"
                
                dynamic_schema.append(
                    Field(name=col, dtype=TYPE_MAP[feast_dtype_str])
                )
        logger.info("🚀 Registrando e Materializando Master View...")
        fs_manager.create_view_from_source(
            name="fraud_master_view",
            entities=[Entity(name="TransactionID", join_keys=["TransactionID"])],
            schema=dynamic_schema,
            file_path=master_parquet,
            online=True
        )

        # Sincroniza com o banco Online (SQLite/Redis)
        fs_manager.materialize()
        
        logger.info("✅ Dataset 'Gold' pronto e Master View online!")

    except Exception as e:
        logger.error(f"❌ Erro na composição do dataset: {e}")
        raise

if __name__ == "__main__":
    # Caminhos baseados na sua estrutura DVC
    TRANSACTIONS_RAW = "data/raw/train_transaction.csv"
    GOLD_TABLE = "data/processed/fraud_table"
    
    build_gold_table(TRANSACTIONS_RAW, GOLD_TABLE)