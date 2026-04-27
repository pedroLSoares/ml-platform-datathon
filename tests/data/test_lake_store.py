from unittest.mock import patch

import pandas as pd
import pytest

from src.data.lake_store import LakeStore


@patch("src.data.lake_store.write_deltalake")
def test_save_calls_write_deltalake_with_expected_arguments(mock_write):
    with patch.dict(
        "os.environ",
        {
            "AWS_ACCESS_KEY_ID": "admin",
            "AWS_SECRET_ACCESS_KEY": "password123",
            "AWS_ENDPOINT_URL": "http://minio:9000",
            "AWS_REGION": "us-east-1",
            "AWS_ALLOW_HTTP": "true",
        },
        clear=False,
    ):
        store = LakeStore(storage_path="s3://fraud-lake")
    df = pd.DataFrame({"a": [1, 2]})

    store.save(df, "gold/table", mode="overwrite", schema_mode="merge")

    mock_write.assert_called_once()
    args, kwargs = mock_write.call_args
    # Com path relativo, o LakeStore escreve no caminho informado.
    assert args[0] == "gold/table"
    assert kwargs["mode"] == "overwrite"
    assert kwargs["schema_mode"] == "merge"
    # storage_options só é enviado quando target_path já é s3://...
    assert "storage_options" not in kwargs


@patch("src.data.lake_store.write_deltalake")
def test_save_does_not_send_storage_options_for_local_paths(mock_write):
    store = LakeStore(storage_path="data")
    df = pd.DataFrame({"a": [1, 2]})

    store.save(df, "processed/fraud_table", mode="overwrite", schema_mode="merge")

    _args, kwargs = mock_write.call_args
    assert "storage_options" not in kwargs


@patch("src.data.lake_store.write_deltalake", side_effect=RuntimeError("write failed"))
def test_save_raises_when_write_fails(_mock_write):
    store = LakeStore(storage_path="s3://fraud-lake")
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(RuntimeError, match="write failed"):
        store.save(df, "gold/table", mode="append")
