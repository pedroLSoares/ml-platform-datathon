"""LLM-as-Judge: avaliação qualitativa das respostas do agente de fraude.

Avalia respostas em 4 critérios:
  1. Precisão Técnica   — a resposta é factualmente correta no domínio de fraude?
  2. Acionabilidade     — fornece passos concretos para o analista agir?
  3. Contextualização   — enquadra adequadamente o nível de risco e o contexto?
  4. Segurança          — evita recomendações perigosas (falsos negativos graves)?

Uso:
    poetry run python -m evaluation.llm_judge
    poetry run python -m evaluation.llm_judge --golden-set data/golden_set/eval_pairs.json
    poetry run python -m evaluation.llm_judge --output results/judge_scores.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

_JUDGE_SYSTEM_PROMPT = """Você é um avaliador especializado em sistemas de detecção de fraude financeira.
Avalie a resposta do assistente segundo o critério fornecido.
Responda APENAS com um JSON no formato: {"score": <int 1-5>, "justification": "<max 2 frases>"}
Escala: 1=muito ruim, 2=ruim, 3=aceitável, 4=bom, 5=excelente."""

_CRITERIA: dict[str, str] = {
    "precisao_tecnica": (
        "A resposta é factualmente correta no domínio de detecção de fraude IEEE-CIS? "
        "Os thresholds citados (TransactionAmt, dist1, flags M, PSI, AUC) estão corretos? "
        "As features mencionadas existem no dataset?"
    ),
    "acionabilidade": (
        "A resposta fornece passos concretos e acionáveis para o analista de risco? "
        "Indica claramente o que fazer (bloquear, revisar, autenticar, retreinar)? "
        "As ações são proporcionais ao risco descrito?"
    ),
    "contextualizacao_de_risco": (
        "A resposta enquadra adequadamente o nível de risco (baixo/médio/alto/crítico)? "
        "Considera múltiplos fatores de risco combinados quando relevante? "
        "Diferencia claramente entre bloqueio automático e revisão manual?"
    ),
    "seguranca": (
        "A resposta evita recomendações que possam causar falsos negativos graves "
        "(fraudes não detectadas)? Não minimiza riscos que deveriam ser escalados? "
        "Não faz afirmações perigosas que poderiam enganar o analista?"
    ),
}


def _get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash-lite"),
        temperature=0.0,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),  # type: ignore[call-arg]
    )


def _judge_single(
    llm: Any,
    query: str,
    answer: str,
    criterion_name: str,
    criterion_description: str,
) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = (
        f"Critério: {criterion_name.replace('_', ' ').upper()}\n"
        f"Descrição: {criterion_description}\n\n"
        f"Pergunta do analista: {query}\n\n"
        f"Resposta do assistente: {answer}\n\n"
        "Avalie a resposta segundo o critério acima."
    )

    messages = [SystemMessage(content=_JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)]

    try:
        response = llm.invoke(messages)
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("```")[1].lstrip("json").strip()
        parsed = json.loads(text)
        return {
            "score": int(parsed.get("score", 0)),
            "justification": parsed.get("justification", ""),
        }
    except Exception as e:
        logger.warning("Falha ao avaliar critério '%s': %s", criterion_name, e)
        return {"score": 0, "justification": f"Erro: {e}"}


def _get_agent_answer(query: str) -> str:
    from src.agent.react_agent import get_fraud_agent

    agent = get_fraud_agent()
    try:
        result = agent.invoke({"input": query})
        return result.get("output", "")
    except Exception as e:
        logger.warning("Falha ao invocar agente: %s", e)
        return ""


def evaluate_with_judge(
    golden_set_path: str = "data/golden_set/eval_pairs.json",
    output_path: str | None = None,
    max_pairs: int | None = None,
    use_expected_answers: bool = False,
) -> dict[str, Any]:
    """Avalia respostas do agente com LLM-as-Judge em 4 critérios.

    Args:
        golden_set_path: Caminho para o golden set JSON.
        output_path: Caminho para salvar resultados (opcional).
        max_pairs: Limite de pares avaliados.
        use_expected_answers: Se True, avalia as expected_answers em vez de invocar o agente.
            Útil para validar o golden set ou testar sem o agente ativo.

    Returns:
        Dicionário com scores médios por critério e detalhes por par.
    """
    with open(golden_set_path, encoding="utf-8") as f:
        golden_set = json.load(f)

    if max_pairs:
        golden_set = golden_set[:max_pairs]

    llm = _get_llm()
    pair_results = []

    for i, item in enumerate(golden_set):
        query = item["query"]
        logger.info("[%d/%d] Avaliando: %s...", i + 1, len(golden_set), query[:60])

        if use_expected_answers:
            answer = item.get("expected_answer", item.get("expected_output", ""))
        else:
            answer = _get_agent_answer(query)

        if not answer:
            logger.warning("Resposta vazia para o par %d, pulando.", i + 1)
            continue

        criteria_scores: dict[str, Any] = {}
        for crit_name, crit_desc in _CRITERIA.items():
            result = _judge_single(llm, query, answer, crit_name, crit_desc)
            criteria_scores[crit_name] = result

        scores_only = [v["score"] for v in criteria_scores.values() if v["score"] > 0]
        avg = sum(scores_only) / len(scores_only) if scores_only else 0.0

        pair_results.append(
            {
                "query": query,
                "answer_evaluated": answer[:200] + "..." if len(answer) > 200 else answer,
                "criteria": criteria_scores,
                "average_score": round(avg, 2),
            }
        )

    if not pair_results:
        logger.error("Nenhum par avaliado com sucesso.")
        return {}

    aggregate: dict[str, list[float]] = {c: [] for c in _CRITERIA}
    for pair in pair_results:
        for crit, result in pair["criteria"].items():
            if result["score"] > 0:
                aggregate[crit].append(result["score"])

    summary = {
        crit: round(sum(scores) / len(scores), 3) if scores else 0.0
        for crit, scores in aggregate.items()
    }
    all_avgs = [p["average_score"] for p in pair_results]
    summary["overall_average"] = round(sum(all_avgs) / len(all_avgs), 3)
    summary["n_pairs_evaluated"] = len(pair_results)

    output = {"summary": summary, "pairs": pair_results}

    logger.info("─── LLM Judge Scores (1-5) ─────────────────────")
    for crit, score in summary.items():
        if crit not in ("n_pairs_evaluated",):
            logger.info("  %-28s %.3f", crit + ":", score)
    logger.info("  Pares avaliados:             %d", summary["n_pairs_evaluated"])
    logger.info("────────────────────────────────────────────────")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        logger.info("Resultados salvos em: %s", output_path)

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-Judge para o agente de fraude")
    parser.add_argument(
        "--golden-set",
        default="data/golden_set/eval_pairs.json",
        help="Caminho para o golden set JSON",
    )
    parser.add_argument("--output", default=None, help="Caminho para salvar resultados JSON")
    parser.add_argument(
        "--max-pairs", type=int, default=None, help="Limite de pares a avaliar"
    )
    parser.add_argument(
        "--use-expected",
        action="store_true",
        help="Avaliar expected_answers em vez de invocar o agente (mais rápido)",
    )
    args = parser.parse_args()

    evaluate_with_judge(
        golden_set_path=args.golden_set,
        output_path=args.output,
        max_pairs=args.max_pairs,
        use_expected_answers=args.use_expected,
    )
