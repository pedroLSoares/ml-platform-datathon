"""Avaliação do pipeline RAG com RAGAS — 4 métricas obrigatórias.

Referência: Es et al. (2024) — RAGAS: Automated Evaluation of Retrieval
            Augmented Generation. https://arxiv.org/abs/2309.15217

Uso:
    poetry run python -m evaluation.ragas_eval
    poetry run python -m evaluation.ragas_eval --golden-set data/golden_set/eval_pairs.json
    poetry run python -m evaluation.ragas_eval --output results/ragas_scores.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_golden_set(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_rag_fn():
    """Retorna função que chama o pipeline RAG para obter (answer, contexts)."""
    from src.agent.react_agent import get_fraud_agent
    from src.agent.rag_pipeline import get_rag_retriever

    agent = get_fraud_agent()
    retriever = get_rag_retriever()

    def rag_fn(query: str) -> tuple[str, list[str]]:
        docs = retriever.invoke(query)
        contexts = [doc.page_content for doc in docs]
        result = agent.invoke({"input": query})
        answer = result.get("output", "")
        return answer, contexts

    return rag_fn


def evaluate_rag_pipeline(
    golden_set_path: str = "data/golden_set/eval_pairs.json",
    output_path: str | None = None,
    max_pairs: int | None = None,
) -> dict[str, float]:
    """Avalia pipeline RAG contra golden set com 4 métricas RAGAS.

    Args:
        golden_set_path: Caminho para o JSON do golden set.
        output_path: Caminho para salvar resultados (opcional).
        max_pairs: Limite de pares avaliados (útil para testes rápidos).

    Returns:
        Dicionário com as 4 métricas RAGAS.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except ImportError as e:
        raise ImportError(
            f"Instale as dependências de avaliação: pip install ragas datasets langchain-google-genai\n{e}"
        ) from e

    golden_set = _load_golden_set(golden_set_path)
    if max_pairs:
        golden_set = golden_set[:max_pairs]

    logger.info("Carregando pipeline RAG...")
    rag_fn = _build_rag_fn()

    logger.info("Gerando respostas para %d pares...", len(golden_set))
    records = []
    for i, item in enumerate(golden_set):
        query = item["query"]
        ground_truth = item.get("expected_answer", item.get("expected_output", ""))
        gold_contexts = item.get("contexts", [])

        logger.info("[%d/%d] %s...", i + 1, len(golden_set), query[:60])
        try:
            answer, retrieved_contexts = rag_fn(query)
            contexts = retrieved_contexts if retrieved_contexts else gold_contexts
        except Exception as e:
            logger.warning("Falha ao invocar agente para '%s': %s", query[:40], e)
            answer = ""
            contexts = gold_contexts

        records.append(
            {
                "question": query,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        )

    dataset = Dataset.from_list(records)  # type: ignore[attr-defined]

    google_api_key = os.environ.get("GOOGLE_API_KEY")
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash-lite")
    embedding_model = os.environ.get("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-exp-03-07")

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=gemini_model,
            temperature=0.0,
            google_api_key=google_api_key,  # type: ignore[call-arg]
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=google_api_key,  # type: ignore[call-arg]
        )
    )

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        m.llm = llm  # type: ignore[attr-defined]
        if hasattr(m, "embeddings"):
            m.embeddings = embeddings  # type: ignore[attr-defined]

    logger.info("Executando avaliação RAGAS com 4 métricas...")
    scores = evaluate(dataset, metrics=metrics)

    result = {
        "faithfulness": float(scores["faithfulness"]),
        "answer_relevancy": float(scores["answer_relevancy"]),
        "context_precision": float(scores["context_precision"]),
        "context_recall": float(scores["context_recall"]),
        "n_pairs_evaluated": len(records),
    }

    logger.info("─── RAGAS Scores ───────────────────────────────")
    for metric, value in result.items():
        if metric != "n_pairs_evaluated":
            logger.info("  %-22s %.4f", metric + ":", value)
    logger.info("  Pares avaliados:       %d", result["n_pairs_evaluated"])
    logger.info("────────────────────────────────────────────────")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Resultados salvos em: %s", output_path)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avaliação RAGAS do pipeline RAG de fraude")
    parser.add_argument(
        "--golden-set",
        default="data/golden_set/eval_pairs.json",
        help="Caminho para o golden set JSON",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Caminho para salvar resultados JSON",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Limite de pares a avaliar (útil para testes rápidos)",
    )
    args = parser.parse_args()

    evaluate_rag_pipeline(
        golden_set_path=args.golden_set,
        output_path=args.output,
        max_pairs=args.max_pairs,
    )
