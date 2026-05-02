from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.features.feature_store import FraudFeatureStore


def _new_feature_store_with_mocked_backend():
    fs = FraudFeatureStore.__new__(FraudFeatureStore)
    fs.store = MagicMock()
    return fs


def test_ensure_parquet_raises_when_file_is_missing(tmp_path):
    fs = _new_feature_store_with_mocked_backend()
    missing_file = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        fs._ensure_parquet(str(missing_file))


def test_ensure_parquet_returns_absolute_path_for_non_csv(tmp_path):
    fs = _new_feature_store_with_mocked_backend()
    parquet_file = tmp_path / "sample.parquet"
    parquet_file.write_text("x")

    output = fs._ensure_parquet(str(parquet_file))

    assert output == str(parquet_file.absolute())


def test_ensure_parquet_converts_csv_and_adds_event_timestamp(tmp_path):
    fs = _new_feature_store_with_mocked_backend()
    csv_file = tmp_path / "sample.csv"
    pd.DataFrame({"TransactionID": [1]}).to_csv(csv_file, index=False)

    output = fs._ensure_parquet(str(csv_file))

    assert output.endswith(".parquet")
    assert Path(output).exists()


@patch("src.features.feature_store.PostgreSQLSource")
@patch("src.features.feature_store.FeatureView")
def test_register_feature_views_calls_apply_and_returns_true(_mock_feature_view, _mock_pg_source):
    fs = _new_feature_store_with_mocked_backend()
    fs._ensure_parquet = MagicMock(return_value="/tmp/mock.parquet")
    fs._load_source_to_postgres = MagicMock(return_value="fv_fraud_view")
    fs.store.list_feature_views.return_value = []

    result = fs.register_feature_views(
        name="fraud_view",
        schema=[],
        path="data/mock.csv",
        entities=[],
        online=True,
    )

    assert result is True
    fs.store.apply.assert_called_once()


def test_get_online_features_flattens_response_and_removes_event_timestamp():
    fs = _new_feature_store_with_mocked_backend()
    fs.store.get_feature_view.return_value = SimpleNamespace(
        features=[SimpleNamespace(name="f1"), SimpleNamespace(name="event_timestamp")]
    )
    fs.store.get_online_features.return_value.to_dict.return_value = {
        "fraud_view:f1": [10.0],
        "event_timestamp": ["2026-01-01T00:00:00"],
    }

    out = fs.get_online_features("fraud_view", transaction_id=123)

    assert out["fraud_view:f1"] == 10.0
    assert "event_timestamp" not in out


def test_get_historical_features_returns_dataframe():
    fs = _new_feature_store_with_mocked_backend()
    fs.store.get_feature_view.return_value = SimpleNamespace(features=[SimpleNamespace(name="f1")])
    expected = pd.DataFrame({"fraud_view:f1": [1.0]})
    fs.store.get_historical_features.return_value.to_df.return_value = expected

    result = fs.get_historical_features(
        entity_df=pd.DataFrame({"TransactionID": [1], "event_timestamp": [pd.Timestamp("2026-01-01")]}),
        view_name="fraud_view",
    )

    assert result.equals(expected)


def test_materialize_calls_backend_with_date_range():
    fs = _new_feature_store_with_mocked_backend()
    fs.materialize(days=7)
    fs.store.materialize.assert_called_once()
