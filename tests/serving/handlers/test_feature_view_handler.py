from unittest.mock import patch

from feast.types import Float32, Int64

from src.serving.dto.feature_view_request import FeatureField, FeatureViewRequest
from src.serving.handlers.feature_view_handler import _convert_schema, handle_register_feature_view


def test_convert_schema_maps_supported_types():
    schema = [
        FeatureField(name="TransactionAmt", dtype="float32"),
        FeatureField(name="C1", dtype="int64"),
    ]

    feast_schema = _convert_schema(schema)

    assert len(feast_schema) == 2
    assert feast_schema[0].name == "TransactionAmt"
    assert feast_schema[0].dtype == Float32
    assert feast_schema[1].name == "C1"
    assert feast_schema[1].dtype == Int64


def test_convert_schema_raises_for_unsupported_type():
    schema = [FeatureField(name="bad_col", dtype="float16")]

    try:
        _convert_schema(schema)
        assert False, "Expected ValueError for unsupported dtype"
    except ValueError as exc:
        assert "não suportado" in str(exc)


@patch("src.serving.handlers.feature_view_handler.fs_manager.register_feature_views")
def test_handle_register_feature_view_calls_feature_store(mock_register):
    req = FeatureViewRequest(
        name="identity_view",
        entity_name="transaction_id",
        entity_join_key="TransactionID",
        path="data/processed/identity.parquet",
        schema_fields=[
            FeatureField(name="id_01", dtype="float32"),
            FeatureField(name="id_02", dtype="int64"),
        ],
    )

    handle_register_feature_view(req)

    mock_register.assert_called_once()
    call_kwargs = mock_register.call_args.kwargs
    assert call_kwargs["name"] == "identity_view"
    assert call_kwargs["path"] == "data/processed/identity.parquet"
    assert call_kwargs["online"] is True
    assert len(call_kwargs["schema"]) == 2
