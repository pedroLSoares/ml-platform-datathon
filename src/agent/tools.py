import json
import logging
import os

from langchain.tools import tool
from mlflow.tracking import MlflowClient
from src.models.predict import predict_with_fv

logger = logging.getLogger(__name__)

_MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow_server:5000")
_MODEL_NAME = "Fraud-Detection-Pipeline-Production"


@tool
def predict_fraud(transaction_id: str) -> str:
    """Consulta o modelo de ML para obter a probabilidade de fraude de uma transação.

    Input: ID numérico da transação (TransactionID como string).
    Output: Probabilidade de fraude e classificação (FRAUDE / LEGÍTIMA).
    """
    try:
        prediction, prob, model_bundle = predict_with_fv(int(transaction_id))

        label = "FRAUDE" if prediction == 1 else "LEGÍTIMA"
        return (
            f"TransactionID {transaction_id}: {label} "
            f"(probabilidade: {prob:.1%}, modelo v{model_bundle['version']})"
        )
    except Exception as e:
        logger.error("Erro ao predizer fraude para transação %s: %s", transaction_id, e)
        return f"Erro ao consultar modelo para transação {transaction_id}: {e}"


@tool
def get_transaction_features(transaction_id: str) -> str:
    """Busca as features em tempo real de uma transação no feature store (Feast).

    Input: ID numérico da transação (TransactionID como string).
    Output: Features principais da transação (valores e tipos).
    """
    try:
        from src.features.feature_store import fs_manager

        features = fs_manager.get_online_features(
            view_name="fraud_master_view",
            transaction_id=int(transaction_id),
        )
        if not features:
            return f"Transação {transaction_id} não encontrada no feature store."

        relevant = {
            k: v
            for k, v in features.items()
            if k not in ("event_timestamp", "TransactionID") and v is not None
        }
        return json.dumps(relevant, default=str, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error("Erro ao buscar features da transação %s: %s", transaction_id, e)
        return f"Erro ao acessar feature store para transação {transaction_id}: {e}"


@tool
def search_fraud_patterns(query: str) -> str:
    """Busca padrões de fraude relevantes na base de conhecimento usando busca semântica (RAG).

    Input: Descrição da situação ou pergunta sobre fraude em linguagem natural.
    Output: Padrões de fraude relacionados com sinais de risco e recomendações.
    """
    try:
        from src.agent.rag_pipeline import get_rag_retriever

        retriever = get_rag_retriever()
        docs = retriever.invoke(query)
        if not docs:
            return "Nenhum padrão de fraude similar encontrado para a consulta."
        return "\n\n".join(
            f"[{i + 1}] {doc.page_content}" for i, doc in enumerate(docs[:3])
        )
    except Exception as e:
        logger.error("Erro na busca RAG: %s", e)
        return f"Erro ao buscar padrões de fraude: {e}"


@tool
def get_model_performance(_input: str = "") -> str:
    """Retorna as métricas de performance atuais do modelo de detecção de fraude no MLflow.

    Input: Ignorado (não é necessário nenhum input).
    Output: AUC, AUPRC, F1, Precision e Recall da versão em produção.
    """
    try:
        client = MlflowClient(tracking_uri=_MLFLOW_URI)

        versions = client.search_model_versions(f"name='{_MODEL_NAME}'")
        if not versions:
            return f"Nenhum modelo '{_MODEL_NAME}' registrado no MLflow."

        latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
        run = client.get_run(latest.run_id or "")
        m = run.data.metrics

        lines = [f"Modelo: {_MODEL_NAME} v{latest.version} ({latest.current_stage})"]
        for name, key in [
            ("AUC-ROC", "auc"),
            ("AUPRC", "auprc"),
            ("F1", "f1"),
            ("Precision", "precision"),
            ("Recall", "recall"),
        ]:
            val = m.get(key)
            lines.append(f"  {name}: {val:.4f}" if val is not None else f"  {name}: N/A")
        return "\n".join(lines)
    except Exception as e:
        logger.error("Erro ao buscar métricas do MLflow: %s", e)
        return f"Erro ao consultar MLflow: {e}"


FRAUD_TOOLS = [predict_fraud, get_transaction_features, search_fraud_patterns, get_model_performance]
