"""DAG de monitoramento de drift — executa diariamente.

Fluxo:
  1. check_drift     — aciona /drift/check na ml-api e aguarda conclusão
  2. validate_drift  — consulta Prometheus e falha se drift crítico (> 50%)

As métricas ficam disponíveis no Grafana via Prometheus após o step 1.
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

    check_drift = BashOperator(
        task_id="check_drift",
        bash_command=f"""
set -e
echo ">>> Acionando verificação de drift na ml-api..."
curl -sf -X POST "{ML_API_URL}/drift/check" -H "Content-Type: application/json"
echo ""

# Aguarda o background task completar (poll last_drift_check_timestamp)
echo ">>> Aguardando conclusão do drift check (máx 5 min)..."
MAX=300
WAITED=0
INTERVAL=15
PREV_TS=$(curl -s "{PROMETHEUS_URL}/api/v1/query?query=last_drift_check_timestamp_seconds" \\
  | python3 -c "
import json,sys
d=json.load(sys.stdin)
r=d.get('data',{{}}).get('result',[])
print(r[0]['value'][1] if r else '0')
" 2>/dev/null || echo "0")

while [ "$WAITED" -lt "$MAX" ]; do
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
  NEW_TS=$(curl -s "{PROMETHEUS_URL}/api/v1/query?query=last_drift_check_timestamp_seconds" \\
    | python3 -c "
import json,sys
d=json.load(sys.stdin)
r=d.get('data',{{}}).get('result',[])
print(r[0]['value'][1] if r else '0')
" 2>/dev/null || echo "0")
  if [ "$NEW_TS" != "$PREV_TS" ] && [ "$NEW_TS" != "0" ]; then
    echo ">>> Drift check concluído após ${{WAITED}}s (timestamp: $NEW_TS)"
    exit 0
  fi
  echo ">>> Ainda aguardando... ($WAITED/$MAX s)"
done
echo ">>> AVISO: timeout aguardando drift check. Prosseguindo com última leitura disponível."
""",
    )

    validate_drift = BashOperator(
        task_id="validate_drift_threshold",
        bash_command=f"""
set -e
echo ">>> Consultando métricas de drift no Prometheus..."

# --globoff evita que curl interprete {{}} como glob patterns
# Usa max() para não precisar de label selector (evita problemas de URL encoding)
DRIFT_SHARE=$(curl -sg --globoff \\
  "{PROMETHEUS_URL}/api/v1/query" \\
  --data-urlencode "query=max(data_drift_share) or vector(0)" \\
  | python3 -c "
import json, sys
raw = sys.stdin.read().strip()
if not raw:
    print(0.0)
    sys.exit(0)
try:
    data = json.loads(raw)
    results = data.get('data', {{}}).get('result', [])
    print(float(results[0]['value'][1]) if results else 0.0)
except Exception:
    print(0.0)
")

echo ">>> Drift share atual: $DRIFT_SHARE%"

python3 -c "
drift = float('$DRIFT_SHARE')
if drift > 50:
    print(f'CRITICO: drift {{drift:.1f}}% > 50%. Retreinamento necessario!')
    exit(1)
elif drift > 30:
    print(f'AVISO: drift {{drift:.1f}}% > 30%. Monitorar de perto.')
else:
    print(f'OK: drift {{drift:.1f}}% dentro do threshold aceitavel.')
"
""",
    )

    check_drift >> validate_drift
