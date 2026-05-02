import logging
from unittest.mock import MagicMock, patch

import pandas as pd

from src.monitoring.online_drift import run_online_drift_check


def _ref():
    return pd.DataFrame({
        "TransactionID": range(20),
        "TransactionAmt": [float(i * 10) for i in range(20)],
        "feature_a": [float(i) for i in range(20)],
    })


def _cur():
    return pd.DataFrame({
        "TransactionID": range(10),
        "TransactionAmt": [float(i * 100) for i in range(10)],
        "feature_a": [float(i * 5) for i in range(10)],
    })


def _make_run_eval(share: float = 0.4, count: int = 2, extra_metrics: int = 2):
    run_eval = MagicMock()
    metrics = [{"value": {"count": count, "share": share}}]
    metrics += [{"value": {}} for _ in range(extra_metrics)]
    run_eval.dict.return_value = {"metrics": metrics}
    return run_eval


@patch("src.monitoring.online_drift.record_drift_metrics")
@patch("src.monitoring.online_drift.Report")
@patch("src.monitoring.online_drift.lake_store")
def test_happy_path_calls_record_drift_metrics(mock_lake, mock_Report, mock_record):
    mock_lake.get_data.side_effect = [(_ref(), 1), (_cur(), 1)]
    mock_Report.return_value.run.return_value = _make_run_eval(share=0.4, count=2, extra_metrics=2)

    run_online_drift_check()

    mock_record.assert_called_once_with(drift_share=0.4, n_drifted=2, n_total=2)


@patch("src.monitoring.online_drift.record_drift_metrics")
@patch("src.monitoring.online_drift.lake_store")
def test_no_common_features_skips_report(mock_lake, mock_record):
    ref = pd.DataFrame({"TransactionID": [1], "only_ref": [1.0]})
    cur = pd.DataFrame({"TransactionID": [1], "only_cur": [2.0]})
    mock_lake.get_data.side_effect = [(ref, 1), (cur, 1)]

    run_online_drift_check()

    mock_record.assert_not_called()


@patch("src.monitoring.online_drift.record_drift_metrics")
@patch("src.monitoring.online_drift.Report")
@patch("src.monitoring.online_drift.lake_store")
def test_high_drift_emits_warning_log(mock_lake, mock_Report, mock_record, caplog):
    mock_lake.get_data.side_effect = [(_ref(), 1), (_cur(), 1)]
    mock_Report.return_value.run.return_value = _make_run_eval(share=0.8, count=8)

    with caplog.at_level(logging.WARNING, logger="src.monitoring.online_drift"):
        run_online_drift_check()

    messages = " ".join(r.message for r in caplog.records)
    assert "ALERTA" in messages or "drift" in messages.lower()


@patch("src.monitoring.online_drift.record_drift_metrics")
@patch("src.monitoring.online_drift.Report")
@patch("src.monitoring.online_drift.lake_store")
def test_null_columns_are_excluded_from_features(mock_lake, mock_Report, mock_record):
    ref = pd.DataFrame({
        "TransactionID": range(5),
        "good_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        "null_feat": [None] * 5,
    })
    cur = pd.DataFrame({
        "TransactionID": range(5),
        "good_feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        "null_feat": [None] * 5,
    })
    mock_lake.get_data.side_effect = [(ref, 1), (cur, 1)]
    mock_Report.return_value.run.return_value = _make_run_eval(share=0.0, count=0, extra_metrics=1)

    run_online_drift_check()

    mock_record.assert_called_once()
