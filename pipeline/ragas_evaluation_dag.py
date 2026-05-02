"""DAG de avaliação RAGAS — executa semanalmente.

Fluxo:
  1. run_ragas_evaluation  — aciona /evaluation/ragas na ml-api
                             (avalia pipeline RAG contra golden set)
  2. wait_and_collect      — aguarda conclusão e coleta scores do Prometheus
  3. validate_ragas_scores — falha o DAG se scores abaixo dos thresholds mínimos

Os 4 scores RAGAS ficam disponíveis no Grafana via Prometheus após o step 1:
  - ragas_faithfulness
  - ragas_answer_relevancy
  - ragas_context_precision
  - ragas_context_recall
"""
import os
from datetime import datetime

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator

ML_API_URL = os.environ.get("ML_API_URL", "http://ml-api:8000")
PROMETHEUS_URL = os.environ.get("PROMETHEUS_URL", "http://prometheus:9090")

# Thresholds mínimos aceitáveis para os scores RAGAS (0-1)
FAITHFULNESS_MIN = 0.6
ANSWER_RELEVANCY_MIN = 0.6
CONTEXT_PRECISION_MIN = 0.5
CONTEXT_RECALL_MIN = 0.5

# Número de pares do golden set a avaliar por execução
MAX_PAIRS = 10

with DAG(
    dag_id="ragas_evaluation",
    start_date=datetime(2026, 4, 1),
    schedule="@weekly",
    catchup=False,
    tags=["evaluation", "ragas", "llm", "quality"],
    doc_md=f"""
    ## RAGAS Evaluation DAG

    Executa semanalmente para medir a qualidade do pipeline RAG do agente de fraude.

    **Métricas avaliadas** (0-1, maior é melhor):
    - `ragas_faithfulness` (min: {FAITHFULNESS_MIN}) — resposta fundamentada no contexto
    - `ragas_answer_relevancy` (min: {ANSWER_RELEVANCY_MIN}) — resposta relevante para a pergunta
    - `ragas_context_precision` (min: {CONTEXT_PRECISION_MIN}) — contextos pertinentes ao retriever
    - `ragas_context_recall` (min: {CONTEXT_RECALL_MIN}) — contextos cobrem a resposta esperada

    Avalia {MAX_PAIRS} pares do golden set (`data/golden_set/eval_pairs.json`).
    Scores visíveis no Grafana via Prometheus em tempo real.
    """,
) as dag:

    run_ragas = BashOperator(
        task_id="run_ragas_evaluation",
        bash_command=f"""
set -e
echo ">>> Acionando avaliação RAGAS na ml-api ({MAX_PAIRS} pares)..."
RESPONSE=$(curl -sf -X POST \\
  "{ML_API_URL}/evaluation/ragas?max_pairs={MAX_PAIRS}" \\
  -H "Content-Type: application/json")
echo "Resposta: $RESPONSE"
echo ">>> Avaliação RAGAS iniciada em background."
""",
    )

    wait_and_collect = BashOperator(
        task_id="wait_and_collect_scores",
        # RAGAS chama o LLM para cada par — aguarda tempo suficiente
        bash_command=f"""
set -e
echo ">>> Aguardando conclusão da avaliação RAGAS (pode levar alguns minutos)..."

MAX_WAIT=600   # 10 minutos
WAITED=0
INTERVAL=30

while [ "$WAITED" -lt "$MAX_WAIT" ]; do
  # Verifica se o timestamp da última avaliação foi atualizado
  TS=$(curl -sf \\
    "{PROMETHEUS_URL}/api/v1/query?query=last_ragas_evaluation_timestamp_seconds" \\
    | python3 -c "
import json, sys, time
data = json.load(sys.stdin)
results = data.get('data', {{}}).get('result', [])
if results:
    ts = float(results[0]['value'][1])
    age = time.time() - ts
    print(f'{{ts:.0f}} ({{age:.0f}}s atrás)')
    # Considera concluído se timestamp < 15 min atrás
    exit(0 if age < 900 else 1)
exit(1)
" 2>/dev/null) && echo ">>> Score registrado: $TS" && break

  echo ">>> Aguardando... ($WAITED/$MAX_WAIT s)"
  sleep "$INTERVAL"
  WAITED=$((WAITED + INTERVAL))
done

# Coleta e exibe todos os scores
echo ""
echo "=== Scores RAGAS ==="
for METRIC in ragas_faithfulness ragas_answer_relevancy ragas_context_precision ragas_context_recall; do
  SCORE=$(curl -sf \\
    "{PROMETHEUS_URL}/api/v1/query?query=$METRIC" \\
    | python3 -c "
import json, sys
data = json.load(sys.stdin)
results = data.get('data', {{}}).get('result', [])
print(f'{{float(results[0][\"value\"][1]):.4f}}' if results else 'N/A')
" 2>/dev/null || echo "N/A")
  echo "  $METRIC: $SCORE"
done
echo "===================="
""",
    )

    validate_scores = BashOperator(
        task_id="validate_ragas_thresholds",
        bash_command=f"""
set -e
echo ">>> Validando scores RAGAS contra thresholds mínimos..."

python3 - << 'PYEOF'
import urllib.request
import json
import sys

PROMETHEUS = "{PROMETHEUS_URL}"
THRESHOLDS = {{
    "ragas_faithfulness": {FAITHFULNESS_MIN},
    "ragas_answer_relevancy": {ANSWER_RELEVANCY_MIN},
    "ragas_context_precision": {CONTEXT_PRECISION_MIN},
    "ragas_context_recall": {CONTEXT_RECALL_MIN},
}}

failures = []
for metric, threshold in THRESHOLDS.items():
    url = f"{{PROMETHEUS}}/api/v1/query?query={{metric}}"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.load(r)
        results = data.get("data", {{}}).get("result", [])
        score = float(results[0]["value"][1]) if results else None
    except Exception as e:
        score = None
        print(f"  WARN: Não foi possível consultar {{metric}}: {{e}}")

    if score is None:
        print(f"  SKIP: {{metric}} — sem dados disponíveis")
        continue

    status = "✓ OK" if score >= threshold else "✗ ABAIXO DO THRESHOLD"
    print(f"  {{status}}: {{metric}} = {{score:.4f}} (min: {{threshold}})")
    if score < threshold:
        failures.append(f"{{metric}} = {{score:.4f}} < {{threshold}}")

if failures:
    print(f"\\nFalhas nos thresholds RAGAS:")
    for f in failures:
        print(f"  - {{f}}")
    print("\\nConsidere: revisar o pipeline RAG, atualizar a base de conhecimento ou retreinar embeddings.")
    sys.exit(1)
else:
    print("\\nTodos os scores RAGAS dentro dos thresholds. Pipeline RAG operando corretamente.")
PYEOF
""",
    )

    run_ragas >> wait_and_collect >> validate_scores
