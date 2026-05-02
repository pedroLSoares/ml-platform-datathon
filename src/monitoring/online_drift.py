import logging
from evidently import Report
from evidently.presets import DataDriftPreset
from deltalake import DeltaTable
from src.monitoring.metrics import record_drift_metrics


logger = logging.getLogger(__name__)


def run_online_drift_check():
    """Executa checagem de drift online e publica métricas no Prometheus.

    O fluxo:
    1) carrega base de referência e inferências recentes,
    2) calcula drift com Evidently,
    3) salva relatório HTML,
    4) atualiza métricas agregadas de drift.
    """
    ref_df = DeltaTable("data/processed/fraud_table").to_pandas()
    cur_df = DeltaTable("data/monitoring/inference_logs").to_pandas()

    features = [c for c in ref_df.columns if c in cur_df.columns and c not in ['TransactionID', 'event_timestamp', 'inference_timestamp']]
    
    report = Report(metrics=[DataDriftPreset()])
    run_eval = report.run(
        reference_data=ref_df[features], 
        current_data=cur_df[features]
    )
    
    run_eval.save_html("reports/online_drift_report.html")
    logger.info("📊 Relatório de Drift Online gerado em reports/online_drift_report.html")

    result = run_eval.dict()
    drift_summary = result['metrics'][0]['value']

    drift_share = drift_summary.get('share', 0)
    
    # Contar features com drift
    columns = drift_summary.get('columns', {})
    drifted_features = [
        column_name
        for column_name, column_metrics in columns.items()
        if isinstance(column_metrics, dict) and column_metrics.get('drift_is_detected', False)
    ]
    n_drifted = len(drifted_features)
    n_total = len(features)
    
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
