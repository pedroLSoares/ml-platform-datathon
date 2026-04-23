import logging
from evidently import Report
from evidently.presets import DataDriftPreset
from deltalake import DeltaTable


logger = logging.getLogger(__name__)


def run_online_drift_check():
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
    
    if drift_share > 0.3:
        logger.warning(f"🚨 ALERTA: {drift_share*100:.2f}% das colunas sofreram drift!")


if __name__ == "__main__":
    run_online_drift_check()