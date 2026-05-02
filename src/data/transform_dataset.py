import logging
import pandas as pd
from datetime import datetime, timedelta
from src.features.feature_store import fs_manager
from src.features.feature_engineering import IEEEFeatureTransformer
from feast import Entity, Field
from feast.types import Float32, Int64, String
from src.data.lake_store import lake_store

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def add_event_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Cria `event_timestamp` a partir de `TransactionDT` para uso no Feast.

    Args:
        df: DataFrame de transações com coluna `TransactionDT` em segundos.

    Returns:
        pd.DataFrame: Mesmo dataframe com coluna `event_timestamp` normalizada.
    """
    base_date = datetime(2026, 1, 1, tzinfo=None)
    df['event_timestamp'] = df['TransactionDT'].apply(lambda x: base_date + timedelta(seconds=x))
    df['event_timestamp'] = pd.to_datetime(df['event_timestamp']).dt.tz_localize('UTC')
    return df

def build_gold_table(raw_s3_path: str, gold_path: str, limit: int = 5000):
    """
    Constrói camada Gold a partir de dados RAW e enriquecimento via Feast.

    Etapas principais:
    1) leitura do RAW,
    2) point-in-time join com feature view,
    3) transformação de features,
    4) persistência da tabela Gold,
    5) registro/materialização da master feature view.

    Args:
        raw_s3_path: Caminho da origem RAW.
        gold_path: Destino da Delta Table Gold no lake.
        limit: Limite de linhas para processamento.
    """
    try:
        # 1. LEITURA DO DATASET VIA S3
        logger.info(f"📖 Lendo transações diretamente do S3: {raw_s3_path}")
        
        # O pulo do gato: storage_options permite ao pandas falar com o MinIO
        df_trans = pd.read_csv(
            raw_s3_path, 
            nrows=limit
        )
        
        df_trans = add_event_timestamp(df_trans)

        # 2. ENRIQUECIMENTO VIA FEATURE STORE
        entity_df = df_trans[["TransactionID", "event_timestamp"]]
        
        logger.info("🔗 Consultando 'identity_view' no MinIO para enriquecimento...")
        view_name = "identity_view"
        enriched_features = fs_manager.get_historical_features(
            entity_df=entity_df,
            view_name=view_name
        )

        enriched_features['event_timestamp'] = pd.to_datetime(enriched_features['event_timestamp'], utc=True)
        df_trans['event_timestamp'] = pd.to_datetime(df_trans['event_timestamp'], utc=True)

        df_final = df_trans.merge(enriched_features, on=["TransactionID", "event_timestamp"], how="left")

        # 3. TRANSFORMAÇÃO
        logger.info("🧪 Aplicando IEEEFeatureTransformer...")
        transformer = IEEEFeatureTransformer()
        df_gold = transformer.fit_transform(df_final)
        df_gold = df_gold.reset_index(drop=True)

        # 4. PERSISTÊNCIA NA CAMADA GOLD (S3/DELTA)
        logger.info(f"💾 Sample: {df_gold.head()}")
        logger.info(f"💾 Salvando Tabela Gold (Delta) no MinIO: {gold_path}")
        lake_store.save(df_gold, gold_path, mode="overwrite", schema_mode="overwrite")

        logger.info(f"✅ Sample da Gold:\n{df_gold["event_timestamp"].dtype}")

        # 5. REGISTRO DA MASTER VIEW (Aponte para o S3!)
        # Em vez de salvar um parquet local, vamos usar o caminho da Gold no S3
        # que o lake_store acabou de criar.
        
        dynamic_schema = []
        exclude_cols = ["TransactionID", "isFraud", "event_timestamp"]
        TYPE_MAP = {"float32": Float32, "int64": Int64, "string": String}

        for col in df_gold.columns:
            if col not in exclude_cols:
                col_dtype = str(df_gold[col].dtype)
                if "float" in col_dtype:
                    f_type = "float32"
                elif "int" in col_dtype or "bool" in col_dtype:
                    f_type = "int64"
                else:
                    f_type = "string"
                dynamic_schema.append(Field(name=col, dtype=TYPE_MAP[f_type]))

        logger.info("🚀 Registrando Master View apontando para o S3...")
        
        # Importante: O Feast agora lê o arquivo Gold do S3

        master_parquet = "s3://fraud-lake/gold/fraud_master.parquet"
        df_gold.to_parquet(master_parquet, index=False)
        fs_manager.register_feature_views(
            name="fraud_master_view",
            entities=[Entity(name="TransactionID", join_keys=["TransactionID"])],
            schema=dynamic_schema,
            path=master_parquet,
            online=True
        )

        fs_manager.materialize()
        logger.info("✅ Pipeline completo: RAW (S3) -> GOLD (S3) -> MASTER VIEW (ONLINE)")

    except Exception as e:
        logger.error(f"❌ Erro na composição do dataset: {e}")
        raise
