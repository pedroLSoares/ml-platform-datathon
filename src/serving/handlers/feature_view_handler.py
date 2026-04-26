import logging
from src.serving.dto.feature_view_request import FeatureViewRequest, FeatureField
from feast.types import Float32, Int64, String, Bool
from fastapi import HTTPException
from src.features.feature_store import fs_manager
from typing import List
from feast import (
    Entity,
    Field
)
from feast.value_type import ValueType

TYPE_MAP = {
    "float32": Float32,
    "int64": Int64,
    "string": String,
    "bool": Bool
}
logger = logging.getLogger(__name__)

def _convert_schema(schema_json: List[FeatureField]) -> List[Field]:
    """Transforma a lista de dicts em objetos Field do Feast."""
    feast_schema = []
    for field in schema_json:
        name = field.name
        dtype_str = field.dtype.lower()
        
        # Busca o tipo real no mapa
        feast_type = TYPE_MAP.get(dtype_str)
        if not feast_type:
            raise ValueError(f"Tipo '{dtype_str}' não suportado pelo Feast Manager.")
        
        feast_schema.append(Field(name=name, dtype=feast_type))
    return feast_schema



def handle_register_feature_view(req: FeatureViewRequest):   
    """Orquestra criação de entity/schema e registro da Feature View.

    Args:
        req: Payload da API com nome, caminho e schema de features.
    """
    entity = Entity(
        name="transaction_id",
        join_keys=["TransactionID"],
        value_type=ValueType.INT64
    )
    converted_schema = _convert_schema(req.schema_fields)

    fs_manager.register_feature_views(
        name=req.name,
        schema=converted_schema,
        path=req.path,
        entities=[entity],
        online=True
    )

