# import json
# import logging
# import os

# from langchain.tools import tool
# from mlflow.tracking import MlflowClient

# logger = logging.getLogger(__name__)

# _MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
# _API_URL = os.environ.get("ML_API_URL", "http://localhost:8000")


# @tool
# def predict_fraud(transaction_id: str) -> str:
#     """Consulta o modelo de ML para obter a probabilidade de fraude de uma transação.

#     Input: ID numérico da transação (TransactionID como string).
#     Output: Probabilidade de fraude e classificação (FRAUDE / LEGÍTIMA).
#     """
#     try:
#         import httpx

#         response = httpx.get(
#             f"{_API_URL}/fv/predict",
#             params={"transaction_id": int(transaction_id)},
#             timeout=10.0,
#         )
#         response.raise_for_status()
#         result = response.json()
#         prob = result.get("fraud_probability", 0.0)
#         label = "FRAUDE" if result.get("is_fraud", 0) == 1 else "LEGÍTIMA"
#         return (
#             f"TransactionID {transaction_id}: {label} "
#             f"(probabilidade: {prob:.1%}, modelo v{result.get('model_version', 'N/A')})"
#         )
#     except Exception as e:
#         logger.error("Erro ao predizer fraude para transação %s: %s", transaction_id, e)
#         return f"Erro ao consultar modelo para transação {transaction_id}: {e}"


# @tool
# def get_transaction_features(transaction_id: str) -> str:
#     """Busca as features em tempo real de uma transação no feature store (Feast).

#     Input: ID numérico da transação (TransactionID como string).
#     Output: Features principais da transação (valores e tipos).
#     """
#     try:
#         from src.features.feature_store import fs_manager

#         features = fs_manager.get_online_features(
#             view_name="fraud_master_view",
#             transaction_id=int(transaction_id),
#         )
#         if not features:
#             return f"Transação {transaction_id} não encontrada no feature store."

#         relevant = {
#             k: v
#             for k, v in features.items()
#             if k not in ("event_timestamp",) and v is not None
#         }
#         return json.dumps(relevant, default=str, ensure_ascii=False, indent=2)
#     except Exception as e:
#         logger.error("Erro ao buscar features da transação %s: %s", transaction_id, e)
#         return f"Erro ao acessar feature store para transação {transaction_id}: {e}"


# @tool
# def search_fraud_patterns(query: str) -> str:
#     """Busca padrões de fraude relevantes na base de conhecimento usando busca semântica (RAG).

#     Input: Descrição da situação ou pergunta sobre fraude em linguagem natural.
#     Output: Padrões de fraude relacionados com sinais de risco e recomendações.
#     """
#     try:
#         from src.agent.rag_pipeline import get_rag_retriever

#         retriever = get_rag_retriever()
#         docs = retriever.invoke(query)
#         if not docs:
#             return "Nenhum padrão de fraude similar encontrado para a consulta."
#         return "\n\n".join(
#             f"[{i + 1}] {doc.page_content}" for i, doc in enumerate(docs[:3])
#         )
#     except Exception as e:
#         logger.error("Erro na busca RAG: %s", e)
#         return f"Erro ao buscar padrões de fraude: {e}"


# @tool
# def get_model_performance(_input: str = "") -> str:
#     """Retorna as métricas de performance atuais do modelo de detecção de fraude no MLflow.

#     Input: Ignorado (não é necessário nenhum input).
#     Output: AUC, AUPRC, F1, Precision e Recall da versão em produção.
#     """
#     try:
#         client = MlflowClient(tracking_uri=_MLFLOW_URI)

#         versions = client.get_latest_versions("fraud_model", stages=["Production"])
#         if not versions:
#             versions = client.search_model_versions("name='fraud_model'")
#         if not versions:
#             return "Nenhum modelo 'fraud_model' registrado no MLflow."

#         latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
#         run = client.get_run(latest.run_id)
#         m = run.data.metrics

#         lines = [f"Modelo: fraud_model v{latest.version} ({latest.current_stage})"]
#         for name, key in [("AUC-ROC", "auc"), ("AUPRC", "auprc"), ("F1", "f1"),
#                           ("Precision", "precision"), ("Recall", "recall")]:
#             val = m.get(key)
#             lines.append(f"  {name}: {val:.4f}" if val is not None else f"  {name}: N/A")
#         return "\n".join(lines)
#     except Exception as e:
#         logger.error("Erro ao buscar métricas do MLflow: %s", e)
#         return f"Erro ao consultar MLflow: {e}"


# FRAUD_TOOLS = [predict_fraud, get_transaction_features, search_fraud_patterns, get_model_performance]
