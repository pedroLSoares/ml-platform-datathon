import logging
import os
from functools import lru_cache

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

from src.agent.tools import FRAUD_TOOLS

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Prompt ReAct — variáveis obrigatórias: {tools}, {tool_names}, {input}, {agent_scratchpad}
_REACT_PROMPT = PromptTemplate.from_template(
    """Você é um assistente especializado em detecção de fraude financeira do sistema IEEE-CIS.
Seu papel é ajudar analistas de risco a investigar transações suspeitas, interpretar resultados do modelo de ML e identificar padrões de fraude.

Ferramentas disponíveis:
{tools}

Use EXATAMENTE este formato em cada passo (sem variações):
Thought: [seu raciocínio sobre o próximo passo]
Action: [nome exato da ferramenta — deve ser um de: {tool_names}]
Action Input: [input para a ferramenta]
Observation: [resultado retornado pela ferramenta]
... (repita Thought/Action/Observation quantas vezes necessário)
Thought: Tenho informação suficiente para responder ao analista
Final Answer: [resposta final clara, objetiva e em português]

Pergunta: {input}
{agent_scratchpad}"""
)


@lru_cache(maxsize=1)
def get_fraud_agent(
    model_name: str = _DEFAULT_MODEL,
    temperature: float = 0.0,
) -> AgentExecutor:
    """Retorna agente ReAct para análise de fraude (singleton via cache).

    Args:
        model_name: Modelo Gemini a utilizar. Configurável via GEMINI_MODEL env var.
        temperature: 0.0 para respostas determinísticas (recomendado para análise de risco).

    Returns:
        AgentExecutor com 4 tools: predict_fraud, get_transaction_features,
        search_fraud_patterns, get_model_performance.
    """
    if len(FRAUD_TOOLS) < 3:
        logger.warning("Datathon exige ≥ 3 tools. Disponíveis: %d", len(FRAUD_TOOLS))

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
        api_key=os.environ.get("GOOGLE_API_KEY"),
        # project="prefab-clover-492218-t3",
        max_retries=3,
    )

    agent = create_react_agent(llm=llm, tools=FRAUD_TOOLS, prompt=_REACT_PROMPT)

    return AgentExecutor(
        agent=agent,
        tools=FRAUD_TOOLS,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
