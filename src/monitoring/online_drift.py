import logging
from evidently import Report
from evidently.presets import DataDriftPreset
from src.monitoring.metrics import record_drift_metrics
from src.data.lake_store import lake_store


logger = logging.getLogger(__name__)


def run_online_drift_check():
    """Executa checagem de drift online e publica métricas no Prometheus.

    O fluxo:
    1) carrega base de referência e inferências recentes,
    2) calcula drift com Evidently,
    3) salva relatório HTML,
    4) atualiza métricas agregadas de drift.
    """
    ref_df, _ = lake_store.get_data("data/processed/fraud_table")
    cur_df, _ = lake_store.get_data("monitoring/inference_logs")


    test = cur_df[cur_df["TransactionID"] == 2987004]
    logger.info(f"ref_def sample :\n{ref_df.head()}")
    logger.info(f"cur_def sample :\n{test.head(100)}")

    ignore_cols = ['TransactionID', 'event_timestamp', 'inference_timestamp']
    features = [
        c for c in ref_df.columns 
        if c in cur_df.columns 
        and c not in ignore_cols
        and not ref_df[c].isnull().all()
        and not cur_df[c].isnull().all()
    ]
    
    if not features:
        logger.error("❌ Nenhuma feature válida restou para o cálculo de drift.")
        return
    

    report = Report(metrics=[DataDriftPreset()])
    run_eval = report.run(
        reference_data=ref_df[features], 
        current_data=cur_df[features]
    )
    
    run_eval.save_html("reports/online_drift_report.html")
    logger.info("📊 Relatório de Drift Online gerado em reports/online_drift_report.html")

    result = run_eval.dict()
    drift_summary = result['metrics'][0]['value']

    n_drifted = int(drift_summary.get('count', 0))
    drift_share = drift_summary.get('share', 0)
    
    n_total = len(result['metrics']) - 1

    # Registrar métricas no Prometheus
    record_drift_metrics(
        drift_share=drift_share,
        n_drifted=n_drifted,
        n_total=n_total
    )
    
    if drift_share > 0.3:
        logger.warning(f"🚨 ALERTA: {drift_share*100:.2f}% das colunas sofreram drift! ({n_drifted}/{n_total})")


if __name__ == "__main__":
    run_online_drift_check()
