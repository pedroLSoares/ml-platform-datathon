"""Telemetria online para chamadas ao agente LLM.

Registra cada invocação do agente no MLflow como uma trace:
- latência total e por tool
- número de steps (reasoning hops)
- tools utilizadas
- tamanho do input/output
- erros capturados

Isso permite análise de qualidade e observabilidade sem latência adicional
no caminho crítico (o registro é feito em background via callback).
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Union

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)


class AgentTelemetryCallback(BaseCallbackHandler):
    """Callback LangChain que registra métricas de cada invocação do agente."""

    def __init__(self, run_id: str | None = None) -> None:
        super().__init__()
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self._start_time: float = 0.0
        self._tool_calls: list[dict[str, Any]] = []
        self._llm_calls: int = 0
        self._input_chars: int = 0
        self._output_chars: int = 0

    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs: Any) -> None:
        self._start_time = time.time()
        self._input_chars = len(str(inputs.get("input", "")))

    def on_tool_start(
        self, serialized: dict, input_str: str, **kwargs: Any
    ) -> None:
        tool_name = serialized.get("name", "unknown")
        self._tool_calls.append(
            {"tool": tool_name, "input_len": len(input_str), "start": time.time()}
        )

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        if self._tool_calls:
            last = self._tool_calls[-1]
            last["duration_ms"] = round((time.time() - last.pop("start", time.time())) * 1000, 1)
            last["output_len"] = len(output)
            last["error"] = False

    def on_tool_error(self, error: Union[Exception, KeyboardInterrupt], **kwargs: Any) -> None:
        if self._tool_calls:
            last = self._tool_calls[-1]
            last["duration_ms"] = round((time.time() - last.pop("start", time.time())) * 1000, 1)
            last["error"] = True
            last["error_type"] = type(error).__name__

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self._llm_calls += 1

    def on_chain_end(self, outputs: dict, **kwargs: Any) -> None:
        duration_ms = round((time.time() - self._start_time) * 1000, 1)
        self._output_chars = len(str(outputs.get("output", "")))
        self._log_to_mlflow(duration_ms, error=False)

    def on_chain_error(
        self, error: Union[Exception, KeyboardInterrupt], **kwargs: Any
    ) -> None:
        duration_ms = round((time.time() - self._start_time) * 1000, 1)
        self._log_to_mlflow(duration_ms, error=True, error_type=type(error).__name__)

    def _log_to_mlflow(
        self, duration_ms: float, error: bool, error_type: str = ""
    ) -> None:
        try:
            import mlflow

            tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow_server:5000")
            mlflow.set_tracking_uri(tracking_uri)

            tools_used = list({t["tool"] for t in self._tool_calls})
            tool_error_count = sum(1 for t in self._tool_calls if t.get("error"))

            with mlflow.start_run(
                run_name=f"agent_trace_{self.run_id}",
                experiment_id=_get_or_create_experiment("fraud-agent-telemetry"),
                nested=True,
            ):
                mlflow.log_metrics(
                    {
                        "latency_ms": duration_ms,
                        "reasoning_steps": len(self._tool_calls),
                        "llm_calls": self._llm_calls,
                        "input_chars": self._input_chars,
                        "output_chars": self._output_chars,
                        "tool_errors": tool_error_count,
                    }
                )
                mlflow.log_params(
                    {
                        "tools_used": ",".join(tools_used) if tools_used else "none",
                        "n_tools_called": len(self._tool_calls),
                        "error": str(error),
                        "error_type": error_type,
                        "run_id": self.run_id,
                    }
                )

            logger.debug(
                "Telemetria registrada — run=%s latency=%.0fms steps=%d tools=%s",
                self.run_id,
                duration_ms,
                len(self._tool_calls),
                tools_used,
            )
        except Exception as e:
            # Telemetria nunca deve quebrar o fluxo principal
            logger.warning("Falha ao registrar telemetria no MLflow: %s", e)


def _get_or_create_experiment(name: str) -> str | None:
    """Retorna o experiment_id, criando se não existir."""
    try:
        import mlflow
        exp = mlflow.get_experiment_by_name(name)
        if exp is None:
            return mlflow.create_experiment(name)
        return exp.experiment_id
    except Exception:
        return None
