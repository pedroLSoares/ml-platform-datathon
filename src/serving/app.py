"""FastAPI application — Fraud Detection ML Platform.

Expõe endpoints para o ciclo completo de MLOps:
  - Pipeline de dados (transform, sync)
  - Feature store (register)
  - Treinamento (train)
  - Inferência online (fv/predict, predict)
  - Monitoramento (metrics, drift/check, evaluation/ragas)
  - Agente LLM conversacional (agent/chat)
"""
import logging
import time

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from src.data.lake_store import lake_store
from src.data.transform_dataset import build_gold_table
from src.monitoring.llm_telemetry import AgentTelemetryCallback
from src.monitoring.metrics import (
    get_metrics_text,
    inference_errors,
    record_inference_metrics,
    record_ragas_metrics,
)
from src.monitoring.online_drift import run_online_drift_check
from src.models.predict import get_production_model, predict_with_fv
from src.serving.dto.feature_view_request import FeatureViewRequest
from src.serving.dto.predict_request import PredictRequest
from src.serving.dto.train_request import TrainRequest
from src.serving.dto.transform_request import DataTransformRequest
from src.serving.handlers.feature_view_handler import handle_register_feature_view
from src.serving.handlers.model_handler import MODEL_MAP, MODEL_NAME, run_training_task
from src.serving.schema import EXPECTED_COLUMNS
from src.jobs.sync_online_store import run_sync
from src.agent.react_agent import get_fraud_agent
from src.security.guardrails import InputGuardrail, OutputGuardrail

# ── Constantes ────────────────────────────────────────────────────────────────
_GOLDEN_SET_PATH = "data/golden_set/eval_pairs.json"
_RAGAS_OUTPUT_PATH = "data/evaluation/ragas_latest.json"

app = FastAPI(
    title="Fraud Detection ML Platform",
    description="Plataforma MLOps para detecção de fraudes IEEE-CIS.",
    version="1.0.0",
)

logger = logging.getLogger(__name__)

_input_guardrail = InputGuardrail()
_output_guardrail = OutputGuardrail()


class AgentRequest(BaseModel):
    """Payload para o endpoint do agente ReAct."""

    message: str
    """Pergunta do analista — deve ser do domínio de fraude/transações financeiras."""
    model: str = "gemini-2.5-flash-lite"
    """Modelo Gemini a utilizar. Configurável via variável de ambiente GEMINI_MODEL."""


# ── Healthcheck ───────────────────────────────────────────────────────────────

@app.get("/ping", tags=["healthcheck"])
async def ping() -> dict:
    """Verifica a disponibilidade da API.

    Returns:
        JSON com ``{"message": "Pong!"}`` quando a API está operacional.
    """
    return {"message": "Pong!"}


@app.get("/metrics", response_class=PlainTextResponse, tags=["monitoring"])
async def metrics() -> str:
    """Exporta métricas no formato Prometheus text/plain.

    Scrapeado automaticamente pelo Prometheus a cada 15s.
    Inclui: latência de inferência, scores RAGAS, drift share,
    métricas de treinamento e contadores de erro.

    Returns:
        Texto Prometheus com todas as métricas registradas.
    """
    logger.debug("Métricas solicitadas")
    return get_metrics_text()


# ── Pipeline de dados ─────────────────────────────────────────────────────────

def _run_data_transform_task(raw_s3_path: str, gold_path: str, limit: int) -> None:
    """Executa a transformação RAW → GOLD fora do ciclo HTTP (background task).

    Lê o CSV bruto do MinIO, executa a feature engineering via
    ``IEEEFeatureTransformer`` e persiste a Delta Table Gold.

    Args:
        raw_s3_path: URI S3 do arquivo CSV bruto (ex: ``s3://fraud-lake/raw/train_transaction.csv``).
        gold_path: Caminho relativo de destino no lake store (ex: ``data/processed/fraud_table``).
        limit: Número máximo de linhas a processar.

    Raises:
        Exception: Propaga qualquer erro de I/O ou transformação para os logs.
    """
    logger.info("Iniciando transformação — RAW: %s | GOLD: %s | limit: %d", raw_s3_path, gold_path, limit)
    try:
        build_gold_table(raw_s3_path, gold_path, limit)
        logger.info("Transformação concluída com sucesso")
    except Exception as exc:
        logger.error("Erro na transformação de dataset: %s", exc, exc_info=True)
        raise


@app.post("/transform-dataset", tags=["pipeline"])
async def transform_dataset(req: DataTransformRequest, background_tasks: BackgroundTasks) -> dict:
    """Aciona a transformação RAW → GOLD em background.

    A transformação é assíncrona para evitar timeout HTTP. Monitore o progresso
    pelos logs da API ou acesse a Delta Table Gold no MinIO após a conclusão.

    Args:
        req: Configuração da transformação (caminho RAW, destino Gold, limite de linhas).
        background_tasks: Injeção do FastAPI para execução em background.

    Returns:
        Status ``"initiated"`` com a configuração recebida e próximos passos sugeridos.

    Raises:
        HTTPException 500: Falha ao enfileirar a tarefa em background.
    """
    try:
        background_tasks.add_task(
            _run_data_transform_task,
            req.raw_path,
            req.gold_path,
            req.limit,
        )
        return {
            "status": "initiated",
            "message": "Transformação de dataset iniciada em background",
            "config": {"raw_path": req.raw_path, "gold_path": req.gold_path, "limit": req.limit},
            "next_steps": [
                "1. Aguarde o processamento (tempo varia conforme o limite)",
                "2. Monitore os logs da API",
                "3. Valide a tabela Gold em s3://fraud-lake/<gold_path>",
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Erro ao iniciar transformação: %s", exc)
        raise HTTPException(status_code=500, detail=f"Erro ao iniciar transformação: {exc}") from exc


@app.post("/sync-dataset", tags=["pipeline"])
async def sync_dataset() -> dict:
    """Materializa as features mais recentes para o online store do Feast.

    Deve ser executado após ``/transform-dataset`` ou quando novas features precisam
    estar disponíveis para inferência em tempo real via ``/fv/predict``.

    Returns:
        Resultado da materialização do Feast.
    """
    return run_sync()


@app.get("/datasets/versions", tags=["pipeline"])
async def get_dataset_versions() -> list:
    """Retorna as versões disponíveis dos datasets no lake store.

    Returns:
        Dicionário com os datasets registrados e suas versões.
    """
    return lake_store.get_dataset_versions()


# ── Feature Store ─────────────────────────────────────────────────────────────

@app.post("/feature-view/register", tags=["feature-store"])
async def register_feature_view(req: FeatureViewRequest) -> dict:
    """Registra uma Feature View no Feast a partir de um arquivo de dados.

    Carrega o arquivo (Parquet ou CSV) no PostgreSQL offline store, registra
    o schema no Feast registry (MinIO S3) e habilita serving no online store.

    Args:
        req: Definição da Feature View — nome, entidade, caminho do arquivo e schema.

    Returns:
        Confirmação com o nome da view registrada e flag ``online_enabled``.

    Raises:
        HTTPException 500: Falha no carregamento dos dados ou no apply do Feast.
    """
    try:
        handle_register_feature_view(req)
        return {"status": "success", "view_name": req.name, "online_enabled": True}
    except Exception as exc:
        logger.error("Erro ao registrar Feature View: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Treinamento ───────────────────────────────────────────────────────────────

@app.post("/train", tags=["training"])
async def train_model(req: TrainRequest, background_tasks: BackgroundTasks) -> dict:
    """Aciona o treinamento do modelo em background.

    O treinamento executa de forma assíncrona e registra todos os artefatos,
    métricas e tags no MLflow Model Registry ao final.

    Args:
        req: Configuração do treinamento — tipo de modelo, hiperparâmetros,
            versão do dataset e proporção de teste.
        background_tasks: Injeção do FastAPI para execução em background.

    Returns:
        Confirmação com o nome do modelo e versão do dataset usados.

    Raises:
        HTTPException 400: Tipo de modelo não suportado (deve ser ``"lightgbm"``).
    """
    if req.model_type not in MODEL_MAP:
        raise HTTPException(status_code=400, detail="Modelo inválido")
    background_tasks.add_task(run_training_task, req)
    return {
        "message": "Treinamento iniciado em background",
        "dataset_version": req.data_version,
        "model": req.model_type,
    }


# ── Inferência ────────────────────────────────────────────────────────────────

@app.post("/fv/predict", tags=["inference"])
async def predict_with_feature_view(transaction_id: int) -> dict:
    """Realiza inferência online consultando features no Feast online store.

    Busca as features da transação no SQLite online store do Feast,
    aplica o modelo de produção e registra as métricas no Prometheus.

    Args:
        transaction_id: ID da transação presente no Feast online store.

    Returns:
        Dicionário com ``is_fraud`` (0/1), ``fraud_probability`` (0–1),
        ``model_version`` e ``inference_time_ms``.

    Raises:
        HTTPException 500: Transação não encontrada no feature store ou
            modelo de produção indisponível.
    """
    start_time = time.time()
    try:
        prediction, probability, model_bundle = predict_with_fv(transaction_id)
        inference_time = time.time() - start_time
        record_inference_metrics(
            duration=inference_time,
            fraud_prob=probability,
            prediction=int(prediction[0]),
            model_version=str(model_bundle["version"]),
        )
        return {
            "transaction_id": transaction_id,
            "is_fraud": int(prediction[0]),
            "fraud_probability": round(probability, 4),
            "model_version": model_bundle["version"],
            "inference_time_ms": round(inference_time * 1000, 2),
        }
    except Exception as exc:
        logger.error("Erro na predição (fv): %s", exc)
        inference_errors.labels(model_version="unknown", error_type=type(exc).__name__).inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict", tags=["inference"])
async def predict(req: PredictRequest) -> dict:
    """Realiza predição a partir de payload tabular pré-processado.

    Não consulta o Feast — recebe as features diretamente no body e aplica
    o modelo de produção. Útil para batch scoring ou testes pontuais.

    Args:
        req: Payload com lista de registros (features) e versão opcional do modelo.

    Returns:
        Lista de predições binárias (0/1) e informações do modelo utilizado.

    Raises:
        HTTPException 400: Features obrigatórias ausentes no payload.
        HTTPException 500: Erro interno na inferência.
    """
    try:
        df_input = pd.DataFrame(req.features)
        model = get_production_model(req.model_version or "latest")
        missing_cols = set(EXPECTED_COLUMNS) - set(df_input.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Features ausentes no payload: {sorted(missing_cols)}",
            )
        predictions = model["executor"].predict(df_input[EXPECTED_COLUMNS])
        return {
            "predictions": predictions.tolist(),
            "model_info": {"name": MODEL_NAME, "version": model["version"]},
            "status": "success",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Erro na predição: %s", exc)
        raise HTTPException(status_code=500, detail="Erro ao processar predição.") from exc


# ── Monitoramento ─────────────────────────────────────────────────────────────

@app.post("/drift/check", tags=["monitoring"])
async def drift_check(background_tasks: BackgroundTasks) -> dict:
    """Aciona a verificação de drift online em background.

    Carrega dados de referência (Gold) e inferências recentes, executa o
    ``DataDriftPreset`` do Evidently e publica as métricas no Prometheus.
    Alertas automáticos são disparados quando drift > 30% (warning) ou > 50% (critical).

    Args:
        background_tasks: Injeção do FastAPI para execução em background.

    Returns:
        Status ``"initiated"`` confirmando o enfileiramento da verificação.
    """
    def _run() -> None:
        try:
            run_online_drift_check()
        except Exception as exc:
            logger.error("Erro na verificação de drift: %s", exc, exc_info=True)

    background_tasks.add_task(_run)
    return {"status": "initiated", "message": "Verificação de drift iniciada em background."}


@app.post("/evaluation/ragas", tags=["monitoring"])
async def ragas_evaluation(background_tasks: BackgroundTasks, max_pairs: int = 5) -> dict:
    """Aciona a avaliação RAGAS do pipeline RAG em background.

    Avalia o agente contra o golden set (``data/golden_set/eval_pairs.json``) e
    publica os 4 scores RAGAS no Prometheus para visualização no Grafana.

    Args:
        background_tasks: Injeção do FastAPI para execução em background.
        max_pairs: Número de pares do golden set a avaliar. Valores maiores
            aumentam a precisão mas consomem mais quota da API Gemini.
            Padrão: 5.

    Returns:
        Status ``"initiated"`` com número de pares e endpoint de métricas.
    """
    def _run() -> None:
        try:
            from evaluation.ragas_eval import evaluate_rag_pipeline
            scores = evaluate_rag_pipeline(
                golden_set_path=_GOLDEN_SET_PATH,
                output_path=_RAGAS_OUTPUT_PATH,
                max_pairs=max_pairs,
            )
            record_ragas_metrics(scores)
            logger.info("RAGAS scores registrados: %s", scores)
        except Exception as exc:
            logger.error("Erro na avaliação RAGAS: %s", exc, exc_info=True)

    background_tasks.add_task(_run)
    return {
        "status": "initiated",
        "message": f"Avaliação RAGAS iniciada em background ({max_pairs} pares).",
        "metrics_endpoint": "/metrics",
    }


# ── Agente LLM ────────────────────────────────────────────────────────────────

@app.post("/agent/chat", tags=["agent"])
async def agent_chat(req: AgentRequest) -> dict:
    """Endpoint do agente ReAct para análise de fraude em linguagem natural.

    O agente recebe a mensagem do analista, valida se está no domínio de fraude
    (``InputGuardrail``), executa o loop ReAct com as 4 tools disponíveis e
    sanitiza o output removendo PII (``OutputGuardrail``).

    **Tools disponíveis:**
    - ``predict_fraud``: consulta o modelo de ML para uma transação
    - ``get_transaction_features``: busca features no Feast online store
    - ``search_fraud_patterns``: busca semântica na base de conhecimento (RAG)
    - ``get_model_performance``: retorna métricas atuais do MLflow

    Args:
        req: Mensagem do analista e modelo Gemini a utilizar.

    Returns:
        Dicionário com ``answer`` (resposta final) e ``steps`` (raciocínio do agente
        com ações e observações de cada tool invocada).

    Raises:
        HTTPException 400: Mensagem fora do domínio de fraude ou padrão de
            prompt injection detectado pelo ``InputGuardrail``.
        HTTPException 500: Falha na invocação do agente ou LLM indisponível.
    """
    valid, reason = _input_guardrail.validate(req.message)
    if not valid:
        raise HTTPException(status_code=400, detail=reason)

    telemetry = AgentTelemetryCallback()
    try:
        agent = get_fraud_agent(model_name=req.model)
        result = agent.invoke({"input": req.message}, config={"callbacks": [telemetry]})
        answer = _output_guardrail.sanitize(result["output"])
        steps = [
            {"action": s[0].tool, "input": s[0].tool_input, "observation": s[1]}
            for s in result.get("intermediate_steps", [])
        ]
        return {"answer": answer, "steps": steps}
    except Exception as exc:
        logger.error("Erro no agente: %s", exc)
        raise HTTPException(status_code=500, detail=f"Erro no agente: {exc}") from exc


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)  # nosec B104 - intentional for container deployment
