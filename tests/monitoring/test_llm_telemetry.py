from unittest.mock import MagicMock, patch
from langchain_core.outputs import LLMResult

from src.monitoring.llm_telemetry import AgentTelemetryCallback, _get_or_create_experiment


class TestAgentTelemetryCallbackInit:
    def test_custom_run_id_is_stored(self):
        cb = AgentTelemetryCallback(run_id="abc12345")
        assert cb.run_id == "abc12345"

    def test_auto_run_id_has_eight_chars(self):
        cb = AgentTelemetryCallback()
        assert len(cb.run_id) == 8

    def test_initial_state_is_zeroed(self):
        cb = AgentTelemetryCallback(run_id="x")
        assert cb._start_time == 0.0
        assert cb._tool_calls == []
        assert cb._llm_calls == 0
        assert cb._input_chars == 0
        assert cb._output_chars == 0


class TestAgentTelemetryCallbackEvents:
    def setup_method(self):
        self.cb = AgentTelemetryCallback(run_id="test")

    def test_on_chain_start_records_start_time(self):
        self.cb.on_chain_start({}, {"input": "hello"})
        assert self.cb._start_time > 0

    def test_on_chain_start_records_input_chars(self):
        self.cb.on_chain_start({}, {"input": "hello world"})
        assert self.cb._input_chars == len("hello world")

    def test_on_chain_start_empty_input_records_zero(self):
        self.cb.on_chain_start({}, {})
        assert self.cb._input_chars == 0

    def test_on_tool_start_appends_call_with_tool_name(self):
        self.cb.on_tool_start({"name": "predict_fraud"}, "123")
        assert len(self.cb._tool_calls) == 1
        assert self.cb._tool_calls[0]["tool"] == "predict_fraud"

    def test_on_tool_start_records_input_length(self):
        self.cb.on_tool_start({"name": "t"}, "abc")
        assert self.cb._tool_calls[0]["input_len"] == 3

    def test_on_tool_start_missing_name_defaults_to_unknown(self):
        self.cb.on_tool_start({}, "input")
        assert self.cb._tool_calls[0]["tool"] == "unknown"

    def test_on_tool_end_marks_no_error(self):
        self.cb.on_tool_start({"name": "t"}, "in")
        self.cb.on_tool_end("output text")
        assert self.cb._tool_calls[0]["error"] is False
        assert self.cb._tool_calls[0]["output_len"] == len("output text")
        assert "duration_ms" in self.cb._tool_calls[0]

    def test_on_tool_end_with_no_prior_start_does_not_raise(self):
        self.cb.on_tool_end("output")  # empty _tool_calls

    def test_on_tool_error_marks_error_true(self):
        self.cb.on_tool_start({"name": "t"}, "in")
        self.cb.on_tool_error(RuntimeError("timeout"))
        assert self.cb._tool_calls[0]["error"] is True
        assert self.cb._tool_calls[0]["error_type"] == "RuntimeError"

    def test_on_tool_error_with_no_prior_start_does_not_raise(self):
        self.cb.on_tool_error(ValueError("x"))  # empty _tool_calls

    def test_on_llm_end_increments_counter(self):
        self.cb.on_llm_end(MagicMock(spec=LLMResult))
        self.cb.on_llm_end(MagicMock(spec=LLMResult))
        assert self.cb._llm_calls == 2

    def test_on_chain_end_sets_output_chars(self):
        self.cb._start_time = 1.0
        with patch.object(self.cb, "_log_to_mlflow"):
            self.cb.on_chain_end({"output": "final answer"})
        assert self.cb._output_chars == len("final answer")

    def test_on_chain_error_calls_log_with_error_flag(self):
        self.cb._start_time = 1.0
        with patch.object(self.cb, "_log_to_mlflow") as mock_log:
            self.cb.on_chain_error(ValueError("boom"))
        mock_log.assert_called_once()
        _, kwargs = mock_log.call_args
        assert kwargs["error"] is True
        assert kwargs["error_type"] == "ValueError"


class TestLogToMlflow:
    def setup_method(self):
        self.cb = AgentTelemetryCallback(run_id="t1")

    @patch("src.monitoring.llm_telemetry._get_or_create_experiment", return_value="exp1")
    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.start_run")
    @patch("mlflow.set_tracking_uri")
    def test_logs_metrics_and_params(self, _uri, mock_run, mock_metrics, mock_params, _exp):
        mock_run.return_value.__enter__ = lambda s: s
        mock_run.return_value.__exit__ = MagicMock(return_value=False)

        self.cb._log_to_mlflow(250.0, error=False)

        mock_metrics.assert_called_once()
        logged = mock_metrics.call_args[0][0]
        assert "latency_ms" in logged
        assert logged["latency_ms"] == 250.0

    @patch("src.monitoring.llm_telemetry._get_or_create_experiment", return_value="exp1")
    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.start_run")
    @patch("mlflow.set_tracking_uri")
    def test_logs_error_type_in_params(self, _uri, mock_run, _metrics, mock_params, _exp):
        mock_run.return_value.__enter__ = lambda s: s
        mock_run.return_value.__exit__ = MagicMock(return_value=False)

        self.cb._log_to_mlflow(100.0, error=True, error_type="TimeoutError")

        params = mock_params.call_args[0][0]
        assert params["error"] == "True"
        assert params["error_type"] == "TimeoutError"

    @patch("src.monitoring.llm_telemetry._get_or_create_experiment", return_value="exp1")
    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.start_run")
    @patch("mlflow.set_tracking_uri")
    def test_tool_names_included_in_params(self, _uri, mock_run, _metrics, mock_params, _exp):
        mock_run.return_value.__enter__ = lambda s: s
        mock_run.return_value.__exit__ = MagicMock(return_value=False)
        self.cb.on_tool_start({"name": "search_fraud_patterns"}, "q")
        self.cb.on_tool_end("r")

        self.cb._log_to_mlflow(500.0, error=False)

        params = mock_params.call_args[0][0]
        assert "search_fraud_patterns" in params["tools_used"]

    @patch("mlflow.set_tracking_uri", side_effect=Exception("mlflow unavailable"))
    def test_mlflow_failure_does_not_raise(self, _mock):
        self.cb._log_to_mlflow(100.0, error=False)  # must NOT raise


class TestGetOrCreateExperiment:
    @patch("mlflow.get_experiment_by_name")
    def test_returns_existing_experiment_id(self, mock_get):
        mock_exp = MagicMock()
        mock_exp.experiment_id = "42"
        mock_get.return_value = mock_exp
        assert _get_or_create_experiment("exp") == "42"

    @patch("mlflow.create_experiment", return_value="99")
    @patch("mlflow.get_experiment_by_name", return_value=None)
    def test_creates_experiment_when_not_found(self, _get, _create):
        assert _get_or_create_experiment("new") == "99"

    @patch("mlflow.get_experiment_by_name", side_effect=Exception("down"))
    def test_returns_none_on_error(self, _mock):
        assert _get_or_create_experiment("exp") is None
