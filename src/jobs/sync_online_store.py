import logging
from datetime import datetime
from src.features.feature_store import fs_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("OnlineSyncJob")

def run_sync():
    logger.info(f"🕒 Iniciando sincronização TOTAL (Full Materialize): {datetime.now()}")
    
    try:
        # 1. Definimos um range largo o suficiente para cobrir seus dados
        # Como seu add_event_timestamp começa em 2026-01-01:
        start_date = datetime(2025, 1, 1) 
        end_date = datetime(2027, 1, 1) # Margem de segurança

        # 2. O 'materialize' (sem o incremental) FORÇA a leitura de todo o range
        # Isso vai apagar os nulos no SQLite e colocar os zeros do seu novo Parquet
        fs_manager.store.materialize(
            start_date=start_date,
            end_date=end_date
        )
        
        logger.info(f"✅ Sincronização TOTAL concluída. Range: {start_date} até {end_date}")

    except Exception as e:
        logger.error(f"❌ Falha no Job de Sincronização: {e}")

if __name__ == "__main__":
    run_sync()