# Plano de Conformidade LGPD

> Lei nº 13.709/2018 — Lei Geral de Proteção de Dados Pessoais
> Aplicado ao contexto do ML Fraud Detection Platform (IEEE-CIS Dataset)

---

## 1. Escopo e Base Legal

### 1.1 Natureza dos Dados

O sistema processa dados do **IEEE-CIS Fraud Detection Dataset** — conjunto de dados anonimizados de transações de e-commerce cedidos pela Vesta Corporation para fins de pesquisa. Os dados não contêm:
- Nome completo do titular
- CPF ou documento de identidade diretamente legível
- Endereço residencial completo
- Número de cartão completo (apenas parcial mascarado)

Os dados **contêm** informações que, combinadas, podem reidentificar indiretamente um titular:
- Domínios de email (`P_emaildomain`, `R_emaildomain`)
- Fragmentos de identificador de cartão (`card1`–`card6`)
- Informações de dispositivo (`DeviceInfo`, `DeviceType`, `id_31`)
- Endereços regionais codificados (`addr1`, `addr2`)

### 1.2 Base Legal (Art. 7º LGPD)

| Atividade | Base Legal |
|---|---|
| Treinamento do modelo | Art. 7º, IX — legítimo interesse do controlador (prevenção de fraude) |
| Inferência em tempo real | Art. 7º, IX — legítimo interesse; Art. 7º, II — cumprimento de obrigação legal |
| Armazenamento de logs de inferência | Art. 7º, IX — legítimo interesse (auditoria e rastreabilidade) |
| Análise via agente LLM | Art. 7º, IX — legítimo interesse do operador |

---

## 2. Mapeamento de Dados Pessoais

### 2.1 Inventário de Dados (Art. 37º LGPD — Registro de Operações)

| Dado | Classificação | Localização no Sistema | Retenção |
|---|---|---|---|
| Fragmentos de card ID (`card1`–`card6`) | Dados pessoais (pseudonimizados) | Delta Lake GOLD, Feast online store | 365 dias (TTL Feast) |
| Domínios de email | Dados pessoais (pseudonimizados) | Delta Lake GOLD, Feast online store | 365 dias |
| Informação de dispositivo | Dados pessoais (pseudonimizados) | Delta Lake GOLD, Feast online store | 365 dias |
| Logs de inferência | Dados derivados (probabilidade + predição) | `data/monitoring/inference_logs` (Delta) | Indefinido — definir política |
| TransactionID | Pseudônimo (chave de junção) | Todas as camadas | 365 dias |

### 2.2 Dados Sensíveis (Art. 11º LGPD)

Nenhum dado das categorias especiais (raça, saúde, biometria, opinião política, etc.) foi identificado no dataset IEEE-CIS.

---

## 3. Princípios LGPD Aplicados

### 3.1 Finalidade (Art. 6º, I)

Os dados são utilizados **exclusivamente** para detecção de fraude. O agente LLM é restrito ao mesmo domínio pelo `InputGuardrail` (validação de palavras-chave e bloqueio de perguntas fora do escopo).

### 3.2 Adequação (Art. 6º, II)

O sistema processa apenas as features necessárias para a predição. Features de identidade (`id_01`–`id_38`) são incluídas por relevância estatística para detecção de fraude, não por conveniência.

### 3.3 Necessidade e Minimização (Art. 6º, III)

- Features excluídas do treinamento: `TransactionID` (chave, não preditora), `event_timestamp` (metadado)
- O agente LLM **não tem acesso direto** ao dataset bruto — acessa apenas features materializadas no online store

### 3.4 Qualidade dos Dados (Art. 6º, V)

- Dados RAW versionados por DVC com hash MD5
- Delta Lake garante atomicidade e histórico de versões (ACID)
- Drift detection via Evidently monitora degradação de qualidade dos dados em produção

### 3.5 Transparência (Art. 6º, VI)

- Model Card disponível em `docs/MODEL_CARD.md`
- System Card disponível em `docs/SYSTEM_CARD.md`
- Logs de inferência auditáveis em `data/monitoring/inference_logs`

### 3.6 Segurança (Art. 6º, VII e Art. 46º)

| Controle | Implementação |
|---|---|
| Proteção de PII no output | Presidio `AnonymizerEngine` (`OutputGuardrail`) |
| Proteção contra injeção | Regex patterns no `InputGuardrail` |
| Credenciais não hardcoded | Variáveis de ambiente (`.env`, `docker-compose.yaml`) |
| Acesso ao data lake | Credenciais MinIO via env vars; não expostas em código |
| Logs de incidentes | Nível WARNING para detecção de PII e injeção |

### 3.7 Não Discriminação (Art. 6º, IX)

Ver análise de fairness em `docs/MODEL_CARD.md` — nenhum atributo demográfico protegido identificado como feature do modelo.

---

## 4. Direitos dos Titulares (Arts. 17–22 LGPD)

| Direito | Implementação Atual | Gap |
|---|---|---|
| Confirmação de tratamento | System Card disponível | API de consulta não implementada |
| Acesso aos dados | Logs auditáveis no Delta Lake | Endpoint de consulta por TransactionID não exposto |
| Correção | Não aplicável (dados históricos de pesquisa) | — |
| Anonimização / Bloqueio | Dados já são pseudonimizados na origem | — |
| Portabilidade | Formato Delta Lake / Parquet (aberto) | — |
| Eliminação | Não implementado | **Gap — implementar antes de produção** |
| Revogação de consentimento | Não aplicável (base: legítimo interesse) | — |

---

## 5. Transferência Internacional de Dados (Art. 33º LGPD)

| Serviço | País | Transferência |
|---|---|---|
| Google Gemini API | EUA | Sim — queries do agente são enviadas à API Google |
| HuggingFace Hub | EUA | Sim — download único do modelo de embeddings (não envia dados de transações) |
| MinIO (self-hosted) | Local / Datacenter próprio | Não |

**Ação requerida para Google Gemini**: as queries enviadas ao Gemini contêm `transaction_id` e resultados de features. Verificar conformidade com Art. 33º, III (país com nível de proteção adequado) ou Art. 33º, II (cláusulas contratuais padrão).

---

## 6. Incidentes de Segurança (Art. 48º LGPD)

**Plano de resposta**:
1. Detecção: alertas Prometheus + logs Loki com nível ERROR/WARNING
2. Contenção: endpoint `/agent/chat` pode ser desativado via configuração de ambiente
3. Notificação à ANPD: dentro de 2 dias úteis para incidentes de alto risco
4. Comunicação aos titulares: quando aplicável e identificável

**Contato do DPO (Encarregado)**: pedrohenrique.levada@gmail.com

---

## 7. Ações Prioritárias Antes de Produção

| Prioridade | Ação |
|---|---|
| Alta | Definir política de retenção para `data/monitoring/inference_logs` |
| Alta | Avaliar conformidade da transferência de dados para Google Gemini API |
| Alta | Implementar endpoint de eliminação de dados por TransactionID |
| Média | Adicionar autenticação na API (OAuth2 ou API Key) |
| Média | Documentar processo formal de resposta a solicitações de titulares |
| Baixa | Adicionar registro de operações de tratamento (Art. 37º) automatizado |
