from unittest.mock import MagicMock, patch

import pytest

from src.jobs.sync_online_store import run_sync


@patch("src.jobs.sync_online_store.fs_manager")
def test_run_sync_calls_materialize(mock_fs_manager):
    mock_fs_manager.store = MagicMock()

    run_sync()

    mock_fs_manager.store.materialize.assert_called_once()


@patch("src.jobs.sync_online_store.fs_manager")
def test_run_sync_reraises_materialize_errors(mock_fs_manager):
    mock_fs_manager.store = MagicMock()
    mock_fs_manager.store.materialize.side_effect = RuntimeError("sync error")

    with pytest.raises(RuntimeError, match="sync error"):
        run_sync()
