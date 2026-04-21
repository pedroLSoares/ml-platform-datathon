import logging
from datetime import datetime
from src.features.feature_store import fs_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("OnlineSyncJob")

def run_sync():
    """
    Lê todas as Feature Views e sincroniza com o Online Store.
    """
    logger.info(f"🕒 Iniciando ciclo de sincronização: {datetime.now()}")
    
    try:
        # O Feast lista todas as views registradas no registry.db
        all_views = fs_manager.store.list_feature_views()
        
        online_views = [fv.name for fv in all_views if fv.online]
        
        if not online_views:
            logger.info("Nenhuma Feature View com 'online=True' encontrada para sincronizar.")
            return

        logger.info(f"Views para sincronizar: {online_views}")

        # Materialização Incremental: A inteligência do Feast em ação
        # Ele só puxa o que mudou desde o último job
        fs_manager.store.materialize_incremental(end_date=datetime.now())
        
        logger.info("✅ Sincronização Offline -> Online concluída com sucesso.")

    except Exception as e:
        logger.error(f"❌ Falha no Job de Sincronização: {e}")

if __name__ == "__main__":
    run_sync()