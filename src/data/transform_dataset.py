import pandas as pd
import numpy as np
import os
import logging
from deltalake.writer import write_deltalake

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def reduce_mem_usage(df):
    """ Otimização de tipos para economizar RAM no IEEE-CIS """
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object:
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                else: df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.float32)
        else:
            df[col] = df[col].astype('category')
    return df

def build_processed_table(raw_path: str, processed_path: str):
    try:
        logger.info("Lendo CSVs da pasta data/raw/...")
        train_trans = pd.read_csv(os.path.join(raw_path, "train_transaction.csv"), nrows=100000)  # Lendo apenas 100k linhas para teste
        train_ident = pd.read_csv(os.path.join(raw_path, "train_identity.csv"), nrows=100000)  # Lendo apenas 100k linhas para teste

        logger.info("Executando Join (Transaction + Identity)...")
        df_processed = pd.merge(train_trans, train_ident, on='TransactionID', how='left')

        logger.info("Otimizando uso de memória...")
        df_processed = reduce_mem_usage(df_processed)

        logger.info(f"Salvando tabela consolidada em: {processed_path}")
        # Salvamos em Delta Lake na pasta processed
        write_deltalake(processed_path, df_processed, mode="overwrite")
        
        logger.info("✅ Camada PROCESSED gerada com sucesso!")

    except Exception as e:
        logger.error(f"❌ Erro no processamento: {e}")
        raise

if __name__ == "__main__":
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed/fraud_table" # Caminho alinhado com o professor
    build_processed_table(RAW_DIR, PROCESSED_DIR)