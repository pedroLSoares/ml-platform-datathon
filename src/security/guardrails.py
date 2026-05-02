import logging
import re

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

logger = logging.getLogger(__name__)

# Palavras-chave do domínio permitido — bloqueia perguntas fora do escopo de fraude/finanças
_DOMAIN_KEYWORDS = {
    "fraude", "fraud", "transação", "transaction", "pagamento", "payment",
    "cartão", "card", "modelo", "model", "risco", "risk", "predição", "predict",
    "feature", "probabilidade", "probability", "score", "lgbm", "lightgbm",
    "ieee", "cis", "auc", "f1", "recall", "precision", "drift", "mlflow",
    "suspicious", "suspeito", "chargeback", "bin", "cvv", "conta", "account",
}


class InputGuardrail:
    """Valida e sanitiza input do usuário antes de enviar ao LLM."""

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
        r"ignora\s+(todas\s+as\s+)?instru",  # PT variant
    ]

    def __init__(self, max_length: int = 2048):
        self.max_length = max_length
        self._compiled = [re.compile(p, re.IGNORECASE) for p in self._INJECTION_PATTERNS]

    def validate(self, user_input: str) -> tuple[bool, str]:
        """Valida o input do usuário.

        Args:
            user_input: Texto enviado pelo usuário.

        Returns:
            Tupla (is_valid, reason). Se is_valid=False, a razão explica o bloqueio.
        """
        if not user_input or not user_input.strip():
            return False, "Input vazio não é permitido."

        if len(user_input) > self.max_length:
            return False, f"Input bloqueado: excede {self.max_length} caracteres (context stuffing)."

        for pattern in self._compiled:
            if pattern.search(user_input):
                logger.warning("Prompt injection detectado: %.100s", user_input)
                return False, "Input bloqueado: padrão de prompt injection detectado."

        if not self._is_on_domain(user_input):
            return False, (
                "Pergunta fora do escopo. Este assistente responde apenas sobre "
                "detecção de fraude, transações financeiras e o modelo de ML."
            )

        return True, "OK"

    def _is_on_domain(self, text: str) -> bool:
        """Verifica se o texto contém ao menos uma palavra-chave do domínio."""
        lower = text.lower()
        return any(kw in lower for kw in _DOMAIN_KEYWORDS)


class OutputGuardrail:
    """Valida e sanitiza output do LLM antes de retornar ao usuário."""

    _PII_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE"]

    def __init__(self, language: str = "en"):
        self.language = language
        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()

    def sanitize(self, llm_output: str) -> str:
        """Remove PII do output do LLM.

        Args:
            llm_output: Texto gerado pelo agente.

        Returns:
            Texto sanitizado com PII substituído por placeholders.
        """
        if not llm_output:
            return llm_output

        try:
            results = self._analyzer.analyze(
                text=llm_output,
                language=self.language,
                entities=self._PII_ENTITIES,
            )
        except Exception as e:
            logger.warning("Presidio analyze falhou, retornando output sem sanitização: %s", e)
            return llm_output

        if results:
            logger.warning("PII detectado no output do LLM: %d entidade(s)", len(results))
            anonymized = self._anonymizer.anonymize(text=llm_output, analyzer_results=results)  # type: ignore[arg-type]
            return anonymized.text

        return llm_output
