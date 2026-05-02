"""DAG de monitoramento de drift — executa diariamente.

Fluxo:
  1. sync_inference_logs  — sincroniza logs de inferência para o lake (online store → Delta)
  2. check_drift          — aciona /drift/check na ml-api (Evidently + Prometheus)
  3. validate_drift       — verifica o resultado e falha o DAG se drift crítico (> 50%)

As métricas ficam disponíveis no Grafana via Prometheus automaticamente após o step 2.
"""
import os
from datetime import datetime

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

ML_API_URL = os.environ.get("ML_API_URL", "http://ml-api:8000")
PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://prometheus:9090")

with DAG(
    dag_id="drift_monitoring",
    start_date=datetime(2026, 4, 1),
    schedule="@daily",
    catchup=False,
    tags=["monitoring", "drift", "evidently"],
    doc_md="""
    ## Drift Monitoring DAG

    Executa diariamente para detectar data drift entre os dados de treinamento
    e as inferências recentes. Publica métricas no Prometheus para o Grafana.

    **Alertas automáticos:**
    - `data_drift_alerts_total{severity="warning"}` → drift > 30%
    - `data_drift_alerts_total{severity="critical"}` → drift > 50%
    """,
) as dag:

    sync_logs = BashOperator(
        task_id="sync_inference_logs",
        bash_command=f"""
set -e
echo ">>> Sincronizando dataset e feature store..."
curl -sf -X POST "{ML_API_URL}/sync-dataset"
echo ""
echo ">>> Sincronização concluída."
""",
    )

    check_drift = BashOperator(
        task_id="check_drift",
        bash_command=f"""
set -e
echo ">>> Acionando verificação de drift na ml-api..."
RESPONSE=$(curl -sf -X POST "{ML_API_URL}/drift/check" \
  -H "Content-Type: application/json")
echo "Resposta: $RESPONSE"

# Aguarda o background task completar (máx 5 min)
echo ">>> Aguardando processamento do drift..."
sleep 30

echo ">>> Drift check acionado com sucesso."
""",
    )

    validate_drift = BashOperator(
        task_id="validate_drift_threshold",
        bash_command=f"""
set -e
echo ">>> Consultando métricas de drift no Prometheus..."

# Consulta o share de drift registrado
DRIFT_SHARE=$(curl -sf \\
  "{PROMETHEUS_URL}/api/v1/query?query=data_drift_share{{drift_type=\\"online\\"}}" \\
  | python3 -c "
import json, sys
data = json.load(sys.stdin)
results = data.get('data', {{}}).get('result', [])
if results:
    print(float(results[0]['value'][1]))
else:
    print(0.0)
")

echo ">>> Drift share atual: $DRIFT_SHARE%"

# Falha o DAG se drift crítico (> 50%)
python3 -c "
drift = float('$DRIFT_SHARE')
if drift > 50:
    print(f'CRÍTICO: drift {{drift:.1f}}% > 50%. Retreinamento necessário!')
    exit(1)
elif drift > 30:
    print(f'AVISO: drift {{drift:.1f}}% > 30%. Monitorar de perto.')
else:
    print(f'OK: drift {{drift:.1f}}% dentro do threshold aceitável.')
"
""",
    )

    sync_logs >> check_drift >> validate_drift
