import logging
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import PlainTextResponse
from pathlib import Path
import time

from src.data.transform_dataset import build_gold_table
from src.serving.dto.train_request import TrainRequest
from src.serving.dto.predict_request import PredictRequest
from src.serving.dto.feature_view_request import FeatureViewRequest
from src.serving.dto.transform_request import DataTransformRequest
from src.serving.schema import EXPECTED_COLUMNS
from src.serving.handlers.model_handler import MODEL_MAP, MODEL_NAME, run_training_task
from src.serving.handlers.feature_view_handler import handle_register_feature_view
from src.monitoring.metrics import record_inference_metrics, inference_errors, get_metrics_text, record_ragas_metrics

from src.jobs.sync_online_store import run_sync
from src.models.predict import predict_with_fv, get_production_model
from src.monitoring.llm_telemetry import AgentTelemetryCallback
from src.monitoring.online_drift import run_online_drift_check
from src.data.lake_store import lake_store



from pydantic import BaseModel
from src.agent.react_agent import get_fraud_agent
from src.security.guardrails import InputGuardrail, OutputGuardrail

app = FastAPI(title="Fraud Detection ML Platform")

_input_guardrail = InputGuardrail()
_output_guardrail = OutputGuardrail()


class AgentRequest(BaseModel):
    message: str
    model: str = "gemini-2.5-flash-lite"

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)




@app.get("/ping")
async def ping():
    """Healthcheck simples para validação de disponibilidade da API."""
    return {
        "message": "Pong!"
    }

@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    """Endpoint de métricas Prometheus"""
    logger.info("Métricas solicitadas")
    return get_metrics_text()

def _run_data_transform_task(raw_s3_path: str, gold_path: str, limit: int):
    """Executa transformação RAW->GOLD fora do ciclo da requisição HTTP."""
    try:
        logger.info("🔄 Iniciando transformação de dataset...")
        logger.info(f"   📥 RAW: {raw_s3_path}")
        logger.info(f"   📤 GOLD: {gold_path}")
        logger.info(f"   📊 Limite: {limit:,} linhas")
        
        build_gold_table(raw_s3_path, gold_path, limit)
        
        logger.info("✅ Transformação de dataset concluída com sucesso!")
    except Exception as e:
        logger.error(f"❌ Erro na transformação de dataset: {str(e)}", exc_info=True)
        raise


@app.post("/sync-dataset")
async def sync_dataset():
    """Endpoint para sincronização de dataset"""
    return run_sync()


@app.post("/drift/check")
async def drift_check(background_tasks: BackgroundTasks):
    """Aciona verificação de drift online em background.

    Carrega dados de referência e inferências recentes, calcula drift
    com Evidently e publica métricas no Prometheus (visíveis no Grafana).
    """
    def _run():
        try:
            run_online_drift_check()
        except Exception as e:
            logger.error("Erro na verificação de drift: %s", e, exc_info=True)

    background_tasks.add_task(_run)
    return {"status": "initiated", "message": "Verificação de drift iniciada em background."}


@app.post("/evaluation/ragas")
async def ragas_evaluation(background_tasks: BackgroundTasks, max_pairs: int = 5):
    """Aciona avaliação RAGAS do pipeline RAG em background.

    Avalia o agente contra o golden set e publica os 4 scores no Prometheus
    para visualização no Grafana. Use max_pairs para controlar o custo/tempo.

    Args:
        max_pairs: Número de pares do golden set a avaliar (default: 5).
    """
    def _run():
        try:
            from evaluation.ragas_eval import evaluate_rag_pipeline
            scores = evaluate_rag_pipeline(
                golden_set_path="data/golden_set/eval_pairs.json",
                output_path="data/evaluation/ragas_latest.json",
                max_pairs=max_pairs,
            )
            record_ragas_metrics(scores)
            logger.info("RAGAS scores registrados no Prometheus: %s", scores)
        except Exception as e:
            logger.error("Erro na avaliação RAGAS: %s", e, exc_info=True)

    background_tasks.add_task(_run)
    return {
        "status": "initiated",
        "message": f"Avaliação RAGAS iniciada em background ({max_pairs} pares).",
        "metrics_endpoint": "/metrics",
    }


@app.post("/transform-dataset")
async def transform_dataset(req: DataTransformRequest, background_tasks: BackgroundTasks):
    """
    Aciona a transformação do dataset (RAW -> GOLD).
    Executa em background para evitar timeout.
    
    Args:
        raw_s3_path: Caminho S3 do arquivo RAW
        gold_path: Caminho de destino da tabela Gold
        limit: Número máximo de linhas a processar
    
    Returns:
        Status da operação iniciada
    """
    try:
        logger.info("📋 Request recebido para transformação de dataset")
        
        # Agendar execução em background
        background_tasks.add_task(
            _run_data_transform_task,
            req.raw_path,
            req.gold_path,
            req.limit
        )
        
        return {
            "status": "initiated",
            "message": "Transformação de dataset iniciada em background",
            "config": {
                "raw_path": req.raw_path,
                "gold_path": req.gold_path,
                "limit": req.limit
            },
            "next_steps": [
                "1. Aguarde o processamento (tempo varia conforme o limite)",
                "2. Monitore os logs da API",
                "3. Valide a tabela Gold em s3://fraud-lake/<gold_path>"
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro ao iniciar transformação: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Erro ao iniciar transformação de dataset: {str(e)}"
        )

@app.post("/feature-view/register")
async def register_feature_view(
    req: FeatureViewRequest
):
    """
    Endpoint versátil para registro de Feature Views.
    Suporta: Upload de arquivos, Caminhos locais/S3 e Queries SQL.
    """
    try:
        handle_register_feature_view(req)

        return {
            "status": "success",
            "view_name": req.name,
            "online_enabled": True
        }

    except Exception as e:
        logger.error(f"❌ Erro ao registrar Feature View: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    """Aciona treinamento do modelo em background"""
    if req.model_type not in MODEL_MAP:
        raise HTTPException(status_code=400, detail="Modelo inválido")
    
    background_tasks.add_task(run_training_task, req)
    
    return {
        "message": "Treinamento iniciado em background",
        "dataset_version": req.data_version,
        "model": req.model_type
    }

@app.get("/datasets/versions")
async def get_dataset_versions():
    """Retorna as versões dos datasets disponíveis"""
    return lake_store.get_dataset_versions()


@app.post("/fv/predict")
async def predictWithFv(transaction_id: int):
    """Realiza inferência online consultando features no Feast."""
    start_time = time.time()
    try:

        prediction, probability, model_bundle = predict_with_fv(transaction_id)

        
        inference_time = time.time() - start_time
        
        # Registrar métricas Prometheus
        record_inference_metrics(
            duration=inference_time,
            fraud_prob=probability,
            prediction=int(prediction[0]),
            model_version=str(model_bundle["version"])
        )

        return {
            "transaction_id": transaction_id,
            "is_fraud": int(prediction[0]),
            "fraud_probability": round(probability, 4),
            "model_version": model_bundle["version"],
            "inference_time_ms": round(inference_time * 1000, 2)
        }

    except Exception as e:
        logger.error(f"❌ Erro na predição: {e}")
        inference_errors.labels(model_version="unknown", error_type=type(e).__name__).inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(req: PredictRequest):
    """Endpoint de predição por payload tabular já pré-processado."""
    import pandas as pd
    try:
        df_input = pd.DataFrame(req.features)
        model = get_production_model(req.model_version or "latest")
        missing_cols = set(EXPECTED_COLUMNS) - set(df_input.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns in input: {list(missing_cols)}",
            )
        df_input = df_input[EXPECTED_COLUMNS]
        predictions = model["executor"].predict(df_input)

        return {
            "predictions": predictions.tolist(),
            "model_info": {
                "name": MODEL_NAME,
                "version": model["version"]
            },
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(status_code=500, detail="Erro ao processar predição.")



@app.post("/agent/chat")
async def agent_chat(req: AgentRequest):
    """Endpoint do agente ReAct para análise de fraude em linguagem natural.

    O agente usa 4 tools: predict_fraud, get_transaction_features,
    search_fraud_patterns e get_model_performance.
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
    except Exception as e:
        logger.error("Erro no agente: %s", e)
        raise HTTPException(status_code=500, detail=f"Erro no agente: {e}")


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting ML Serving API")
    uvicorn.run(app, host="0.0.0.0", port=8000)  # nosec B104 - intentional for container deployment
