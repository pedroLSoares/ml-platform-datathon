# import logging
# import shutil
# from functools import lru_cache
# from pathlib import Path

# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_core.documents import Document
# from langchain_core.vectorstores import VectorStoreRetriever

# logger = logging.getLogger(__name__)

# _INDEX_PATH = Path(__file__).parent.parent.parent / "data" / "knowledge_base" / "faiss_index"

# # Base de conhecimento sobre padrões de fraude do domínio IEEE-CIS
# _FRAUD_PATTERNS: list[dict] = [
#     {
#         "title": "Card-Not-Present (CNP) Fraud",
#         "description": "Fraude em transações online onde o cartão físico não é apresentado. Caracterizada por TransactionAmt elevado, múltiplas tentativas em curto período e uso de email temporário.",
#         "risk_signals": ["TransactionAmt > 500", "múltiplas transações < 5min", "R_emaildomain desconhecido"],
#         "recommendation": "Verificar padrão histórico do dispositivo (DeviceInfo) e domínio de email (R_emaildomain).",
#     },
#     {
#         "title": "Account Takeover (ATO)",
#         "description": "Comprometimento de conta legítima. Sinais: login de localização incomum, mudança de dados cadastrais seguida de transação de alto valor, uso de dispositivo não reconhecido.",
#         "risk_signals": ["novo DeviceInfo", "dist1 > 100 (distância incomum)", "id_31 browser desconhecido"],
#         "recommendation": "Comparar DeviceInfo e dist1 com histórico do usuário. Acionar autenticação step-up.",
#     },
#     {
#         "title": "Friendly Fraud (Chargeback Fraud)",
#         "description": "Usuário legítimo realiza compra e depois contesta a cobrança. Padrão frequente em ProductCD=H (hotel) e ProductCD=W (compras online).",
#         "risk_signals": ["ProductCD in [H, W]", "TransactionAmt > 200", "histórico de chargebacks"],
#         "recommendation": "Verificar histórico de chargebacks via features C1 e C2. Solicitar confirmação dupla.",
#     },
#     {
#         "title": "Card Testing / BIN Attack",
#         "description": "Atacante testa múltiplos cartões com transações de baixo valor para verificar validade antes de uso fraudulento em larga escala.",
#         "risk_signals": ["TransactionAmt < 5", "múltiplos cartões em sequência", "mesmo DeviceInfo"],
#         "recommendation": "Monitorar volume de microtransações por dispositivo em janela de 1 hora.",
#     },
#     {
#         "title": "Indicadores de Match Flags (M1-M9)",
#         "description": "As features M1-M9 representam resultados de verificações de dados (endereço, nome, CVV, email). Múltiplas flags 'F' (falso) aumentam significativamente o risco.",
#         "risk_signals": ["M4=F (verificação de endereço falhou)", "M6=F", "M8=F ou M9=F (identidade não verificada)"],
#         "recommendation": "Transações com 3 ou mais flags M=F devem ser bloqueadas para revisão manual.",
#     },
#     {
#         "title": "Features de Distância e Localização (dist1, dist2)",
#         "description": "dist1 representa a distância entre endereços de cobrança e envio. Valores muito altos indicam envio para localização incomum, frequentemente associado a fraude.",
#         "risk_signals": ["dist1 > 300 (envio muito distante)", "dist2 presente com valor alto"],
#         "recommendation": "Combinar dist1 com análise de R_emaildomain e DeviceInfo para avaliar risco total.",
#     },
#     {
#         "title": "Métricas do Modelo LightGBM",
#         "description": "O modelo usa LightGBM com AUC-ROC como métrica principal. Para datasets desbalanceados (3% fraude), AUPRC é mais informativa que AUC. F1-score balanceia falsos positivos e negativos.",
#         "risk_signals": ["AUC < 0.85: modelo degradado", "Drift PSI > 0.2: retreinamento necessário", "Recall < 0.70: muitos falsos negativos"],
#         "recommendation": "Monitorar AUPRC quinzenalmente. Retreinar quando PSI > 0.2 ou recall cair abaixo de 0.70.",
#     },
#     {
#         "title": "Interpretação de TransactionAmt",
#         "description": "O valor da transação (TransactionAmt) é um dos preditores mais fortes do modelo. Valores acima de 3x a média histórica do cliente aumentam substancialmente o risco.",
#         "risk_signals": ["TransactionAmt > 1000", "TransactionAmt muito abaixo de 1 (card testing)", "variância alta em curto período"],
#         "recommendation": "Normalizar pelo perfil histórico do cliente. Usar C1 e C2 para contexto do padrão de compras.",
#     },
# ]


# def _build_documents() -> list[Document]:
#     docs = []
#     for p in _FRAUD_PATTERNS:
#         content = (
#             f"**{p['title']}**\n"
#             f"{p['description']}\n"
#             f"Sinais de risco: {', '.join(p['risk_signals'])}\n"
#             f"Recomendação: {p['recommendation']}"
#         )
#         docs.append(Document(page_content=content, metadata={"title": p["title"]}))
#     return docs


# @lru_cache(maxsize=1)
# def get_rag_retriever(k: int = 3) -> VectorStoreRetriever:
#     """Retorna retriever RAG com índice FAISS. Construído na primeira chamada e cacheado."""
#     embeddings = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
#         model_kwargs={"device": "cpu"},
#         encode_kwargs={"normalize_embeddings": True},
#     )

#     index_path = str(_INDEX_PATH)
#     if _INDEX_PATH.exists():
#         logger.info("Carregando índice FAISS existente em %s", index_path)
#         vectorstore = FAISS.load_local(
#             index_path, embeddings, allow_dangerous_deserialization=True
#         )
#     else:
#         logger.info("Construindo índice FAISS a partir da base de conhecimento")
#         docs = _build_documents()
#         vectorstore = FAISS.from_documents(docs, embeddings)
#         _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
#         vectorstore.save_local(index_path)
#         logger.info("Índice FAISS salvo em %s", index_path)

#     return vectorstore.as_retriever(search_kwargs={"k": k})


# def rebuild_index() -> None:
#     """Reconstrói o índice FAISS forçando recriação (ex: após atualizar a base de conhecimento)."""
#     get_rag_retriever.cache_clear()
#     if _INDEX_PATH.exists():
#         shutil.rmtree(_INDEX_PATH)
#         logger.info("Índice FAISS removido")
#     get_rag_retriever()
#     logger.info("Índice FAISS reconstruído com sucesso")
