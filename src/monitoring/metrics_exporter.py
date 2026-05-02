from prometheus_client import start_http_server, Gauge
from evidently import Report
from evidently.presets import DataDriftPreset
from deltalake import DeltaTable
import time

# Definindo as métricas que o Grafana vai ler
DRIFT_SHARE = Gauge('ml_model_drift_share', 'Percentual de colunas com drift')
DRIFT_COUNT = Gauge('ml_model_drift_count', 'Número de colunas com drift')
FRAUD_PROB_AVG = Gauge('ml_model_prediction_avg', 'Média da probabilidade de fraude nas últimas inferências')

def update_metrics():
    """Calcula e publica métricas de drift e probabilidade média.

    Lê dados de referência e inferência no Delta Lake, executa `DataDriftPreset`
    e atualiza os Gauges expostos no endpoint Prometheus.
    """
    try:
        ref_df = DeltaTable("s3://fraud-lake/gold/fraud_table").to_pandas()
        cur_df = DeltaTable("s3://fraud-lake/monitoring/inference_logs").to_pandas()
        
        # Filtro básico de features (igual o seu script anterior)
        features = [c for c in ref_df.columns if c in cur_df.columns and c not in ['TransactionID', 'event_timestamp', 'inference_timestamp']]
        
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df[features], current_data=cur_df[features])
        result = report.as_dict()
        
        # Atualiza os Gauges do Prometheus
        drift_val = result['metrics'][0]['value']
        DRIFT_SHARE.set(drift_val['share'])
        DRIFT_COUNT.set(drift_val['count'])
        FRAUD_PROB_AVG.set(cur_df['probability'].tail(100).mean())
        
    except Exception as e:
        print(f"Erro ao atualizar métricas: {e}")

if __name__ == "__main__":
    # Sobe o servidor de métricas na porta 8001 para não conflitar com a API.
    start_http_server(8001)
    print("🚀 Prometheus Exporter rodando na porta 8001")
    while True:
        update_metrics()
        time.sleep(60) # Atualiza a cada minuto
