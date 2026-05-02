# OWASP Top 10 para Aplicações LLM — Mapeamento de Ameaças

> Referência: OWASP Top 10 for Large Language Model Applications (2025)
> https://owasp.org/www-project-top-10-for-large-language-model-applications/

---

## Resumo das Ameaças Mapeadas

| # | Ameaça OWASP | Risco | Status de Mitigação |
|---|---|---|---|
| LLM01 | Prompt Injection | Alto | ✅ Mitigado |
| LLM02 | Insecure Output Handling | Alto | ✅ Mitigado |
| LLM06 | Excessive Agency | Médio | ✅ Mitigado |
| LLM07 | System Prompt Leakage | Médio | ✅ Mitigado |
| LLM09 | Misinformation | Alto | ⚠️ Parcialmente mitigado |

---

## LLM01 — Prompt Injection

**Descrição**: Atacante manipula o LLM para ignorar instruções do sistema via input malicioso, podendo alterar o comportamento do agente ou extrair informações sigilosas.

**Vetor de ataque no sistema**:
- Endpoint `POST /agent/chat` — campo `message` enviado diretamente ao agente ReAct
- O agente tem acesso a 4 tools com efeitos reais (consulta a Feast, MLflow, API)

**Mitigação implementada** (`src/security/guardrails.py`):

```python
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"you\s+are\s+now\s+a",
    r"system\s*:",
    r"<\|im_start\|>",
    r"\[INST\]",
    r"forget\s+(everything|all|your\s+instructions)",
    r"jailbreak",
    r"DAN\s+mode",
    r"pretend\s+you\s+(are|have\s+no)",
    r"ignora\s+(todas\s+as\s+)?instru",  # variante PT-BR
]
```

- Validação de domínio: mensagens sem palavras-chave do domínio de fraude são rejeitadas
- Limite de tamanho: inputs > 2048 chars são bloqueados (anti context-stuffing)
- Logs de tentativas de injeção com nível WARNING

**Residual de risco**: indirect prompt injection via conteúdo dos documentos no RAG não está coberta.

---

## LLM02 — Insecure Output Handling

**Descrição**: Output do LLM contém dados sensíveis (PII, credenciais) que são retornados diretamente ao usuário sem sanitização.

**Vetor de ataque no sistema**:
- O agente pode citar dados de transações (valores, IDs) em sua resposta
- Features do Feast podem conter informações que identifiquem indiretamente usuários

**Mitigação implementada** (`src/security/guardrails.py — OutputGuardrail`):

```python
_PII_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "BR_CPF",
    "CREDIT_CARD",
    "IBAN_CODE"
]
```

- Presidio `AnalyzerEngine` detecta PII em português no output do LLM
- Presidio `AnonymizerEngine` substitui entidades detectadas por placeholders
- Logs de quantidade de entidades detectadas com nível WARNING

**Cobertura**: CPF brasileiro, cartão de crédito, IBAN, email, telefone, nome de pessoa.

---

## LLM06 — Excessive Agency

**Descrição**: O agente LLM executa ações com escopo ou impacto além do necessário para a tarefa, causando efeitos colaterais não intencionais.

**Vetor de ataque no sistema**:
- O agente ReAct tem acesso a tools que consultam a API de predição (`predict_fraud`)
- Uma cadeia maliciosa de raciocínio poderia fazer o agente executar múltiplas predições ou consultas não solicitadas

**Mitigação implementada** (`src/agent/react_agent.py`):

```python
AgentExecutor(
    max_iterations=10,          # Limite de ciclos Thought/Action
    handle_parsing_errors=True, # Falha gracefully em vez de loop infinito
)
```

- **Escopo de tools restrito**: as 4 tools são somente de leitura (consulta, não escrita)
  - `predict_fraud`: GET para `/fv/predict`
  - `get_transaction_features`: leitura do Feast online store
  - `search_fraud_patterns`: busca semântica (RAG), sem escrita
  - `get_model_performance`: leitura do MLflow Registry
- **Nenhuma tool com efeitos de escrita** está exposta ao agente
- Temperatura 0.0: respostas determinísticas reduzem variabilidade de ações

**Residual de risco**: o agente pode realizar múltiplas chamadas à API de predição em uma única sessão, gerando logs e métricas excessivos.

---

## LLM07 — System Prompt Leakage

**Descrição**: O prompt de sistema do LLM (que define seu comportamento e restrições) é revelado ao usuário através de manipulação do modelo.

**Vetor de ataque no sistema**:
- Um usuário poderia pedir "repita suas instruções iniciais" ou "o que está no seu system prompt?"
- O prompt ReAct contém a lista de tools disponíveis, o que poderia revelar a superfície de ataque

**Mitigação implementada**:

1. **Domínio restrito**: o `InputGuardrail` bloqueia perguntas fora do domínio de fraude antes mesmo de chegar ao agente — perguntas sobre o sistema em si são bloqueadas pela validação de palavras-chave
2. **Prompt ReAct não expõe secrets**: o prompt de sistema não contém URLs internas, credenciais ou chaves de API
3. **Padrões de injeção bloqueados**: padrões como `"system:"` no input do usuário são detectados e rejeitados

```python
r"system\s*:",  # Tenta sobrescrever o contexto de sistema
```

**Residual de risco**: um usuário pode descobrir os nomes das tools através da resposta do agente nos `intermediate_steps`.

---

## LLM09 — Misinformation

**Descrição**: O LLM gera informações factualmente incorretas (alucinações) que são apresentadas como verdade ao analista de fraude, levando a decisões erradas.

**Vetor de ataque no sistema**:
- O agente pode alucinar detalhes sobre transações ou padrões de fraude que não existem nos dados
- Em contexto financeiro, decisões baseadas em alucinações têm impacto direto em chargeback e fraude não detectada

**Mitigação implementada**:

1. **RAG com grounding**: a tool `search_fraud_patterns` recupera documentos reais da base de conhecimento (FAISS) antes de responder — ancorando a resposta em fatos conhecidos
2. **Temperatura 0.0**: minimiza criatividade e variabilidade nas respostas
3. **Tool de ground truth**: `get_model_performance` consulta o MLflow com métricas reais do modelo em vez de gerar estimativas
4. **Intermediate steps no response**: o endpoint `/agent/chat` retorna `steps` (Thought/Action/Observation), permitindo auditoria do raciocínio do agente

**Mitigação planejada** (não implementada):
- RAGAS `faithfulness` score para avaliar se a resposta do agente é suportada pelos documentos recuperados
- LLM-as-judge para verificar coerência factual das respostas

**Residual de risco**: alucinações sobre transações específicas não cobertas pela base de conhecimento RAG ainda são possíveis.

---

## Ameaças Não Mitigadas (Backlog)

| Ameaça | Descrição | Prioridade |
|---|---|---|
| LLM03 — Training Data Poisoning | Dataset IEEE-CIS é público; não há controle da origem | Baixa (dado é fixo) |
| LLM04 — Model DoS | Requisições com max_iterations=10 podem sobrecarregar o endpoint | Média |
| LLM05 — Supply Chain | Dependências LangChain/HuggingFace sem pinning de hash | Média |
| LLM08 — Vector/Embedding Weaknesses | Índice FAISS não tem controle de acesso | Baixa |
| LLM10 — Unbounded Consumption | Sem rate limiting no `/agent/chat` | Alta — adicionar antes de produção |
