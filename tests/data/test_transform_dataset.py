from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.transform_dataset import add_event_timestamp, build_gold_table


def test_add_event_timestamp_creates_datetime_column():
    df = pd.DataFrame({"TransactionID": [1, 2], "TransactionDT": [0, 60]})

    out = add_event_timestamp(df.copy())

    assert "event_timestamp" in out.columns
    assert str(out["event_timestamp"].dtype).startswith("datetime64")


@patch("src.data.transform_dataset.fs_manager.materialize")
@patch("src.data.transform_dataset.fs_manager.register_feature_views")
@patch("src.data.transform_dataset.lake_store.save")
@patch("src.data.transform_dataset.IEEEFeatureTransformer")
@patch("src.data.transform_dataset.fs_manager.get_historical_features")
@patch("src.data.transform_dataset.pd.read_csv")
def test_build_gold_table_happy_path(
    mock_read_csv,
    mock_get_hist,
    mock_transformer_cls,
    mock_lake_save,
    mock_register_fv,
    mock_materialize,
):
    raw_df = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionDT": [10, 20],
            "isFraud": [0, 1],
            "TransactionAmt": [100.0, 200.0],
        }
    )
    mock_read_csv.return_value = raw_df

    hist_df = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "event_timestamp": pd.to_datetime(["2026-01-01 00:00:10", "2026-01-01 00:00:20"]),
            "id_01": [0.1, 0.2],
        }
    )
    mock_get_hist.return_value = hist_df

    transformer = MagicMock()
    transformer.fit_transform.side_effect = lambda x: x
    mock_transformer_cls.return_value = transformer

    with patch("pandas.DataFrame.to_parquet", return_value=None):
        build_gold_table("s3://fraud-lake/raw.csv", "gold/fraud_table", limit=2)

    mock_lake_save.assert_called_once()
    mock_register_fv.assert_called_once()
    mock_materialize.assert_called_once()


@patch("src.data.transform_dataset.pd.read_csv", side_effect=RuntimeError("boom"))
def test_build_gold_table_raises_on_read_error(_mock_read_csv):
    with pytest.raises(RuntimeError, match="boom"):
        build_gold_table("s3://fraud-lake/raw.csv", "gold/fraud_table", limit=2)
