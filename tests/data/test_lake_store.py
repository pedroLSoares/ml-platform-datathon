from unittest.mock import patch

import pandas as pd
import pytest

from src.data.lake_store import LakeStore


@patch("src.data.lake_store.write_deltalake")
def test_save_calls_write_deltalake_with_expected_arguments(mock_write):
    store = LakeStore(storage_path="s3://fraud-lake")
    df = pd.DataFrame({"a": [1, 2]})

    store.save(df, "gold/table", mode="overwrite", schema_mode="merge")

    mock_write.assert_called_once()
    args, kwargs = mock_write.call_args
    assert args[0] == "s3://fraud-lake/gold/table"
    assert kwargs["mode"] == "overwrite"
    assert kwargs["schema_mode"] == "merge"
    assert "storage_options" in kwargs


@patch("src.data.lake_store.write_deltalake", side_effect=RuntimeError("write failed"))
def test_save_raises_when_write_fails(_mock_write):
    store = LakeStore(storage_path="s3://fraud-lake")
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(RuntimeError, match="write failed"):
        store.save(df, "gold/table", mode="append")
