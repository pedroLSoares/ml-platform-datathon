import logging
from datetime import datetime
from src.features.feature_store import fs_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("OnlineSyncJob")

def run_sync():
    """Executa full materialization do Feast para popular online store.

    Materializa um intervalo fixo amplo para cobrir dados históricos
    utilizados nas consultas online.
    """
    logger.info(f"🕒 Iniciando sincronização TOTAL (Full Materialize): {datetime.now()}")
    
    try:
        start_date = datetime(2025, 1, 1) 
        end_date = datetime(2027, 1, 1)

        fs_manager.store.materialize(
            start_date=start_date,
            end_date=end_date
        )
        
        logger.info(f"✅ Sincronização TOTAL concluída. Range: {start_date} até {end_date}")

    except Exception as e:
        logger.exception(f"❌ Falha no Job de Sincronização: {e}")
        raise e

if __name__ == "__main__":
    run_sync()
