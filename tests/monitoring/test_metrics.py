from src.monitoring.metrics import (
    data_drift_alerts,
    data_drift_checks,
    get_metrics_text,
    inference_requests_total,
    record_drift_metrics,
    record_inference_metrics,
)


def test_record_inference_metrics_increments_counter_with_string_labels():
    model_version = "v-test"
    prediction = 1
    before = inference_requests_total.labels(
        model_version=model_version, prediction_class=str(prediction)
    )._value.get()

    record_inference_metrics(
        duration=0.12, fraud_prob=0.78, prediction=prediction, model_version=model_version
    )

    after = inference_requests_total.labels(
        model_version=model_version, prediction_class=str(prediction)
    )._value.get()
    assert after == before + 1


def test_record_drift_metrics_increments_warning_and_critical_alerts():
    warning_before = data_drift_alerts.labels(severity="warning")._value.get()
    critical_before = data_drift_alerts.labels(severity="critical")._value.get()
    checks_before = data_drift_checks._value.get()

    record_drift_metrics(drift_share=0.6, n_drifted=12, n_total=20)

    warning_after = data_drift_alerts.labels(severity="warning")._value.get()
    critical_after = data_drift_alerts.labels(severity="critical")._value.get()
    checks_after = data_drift_checks._value.get()

    assert warning_after == warning_before + 1
    assert critical_after == critical_before + 1
    assert checks_after == checks_before + 1


def test_get_metrics_text_contains_expected_metric_names():
    metrics_text = get_metrics_text()

    assert "model_inference_requests_total" in metrics_text
    assert "data_drift_alerts_total" in metrics_text
    assert "last_training_timestamp_seconds" in metrics_text
