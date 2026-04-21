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
    final_source_path = None

    if req.path:
        final_source_path = req.path
        logger.info(f"🔗 Usando caminho externo: {final_source_path}")

    # 3. Terceira opção: Query SQL
    elif req.sql_query:
        logger.info(f"🔍 Registrando via Query SQL")
        # fs_manager.create_view_from_source(name, ..., sql_query=sql_query)
        return {"status": "success", "message": "SQL Views serão processadas pelo conector BigQuery/Snowflake."}

    if not final_source_path and not req.sql_query:
        raise HTTPException(status_code=400, detail="É necessário fornecer um arquivo, um path ou uma query SQL.")
    entity = Entity(name=req.entity_name, join_keys=[req.entity_join_key])
    converted_schema = _convert_schema(req.schema_fields)

    fs_manager.create_view_from_source(
            name=req.name,
            entities=[entity],
            schema=converted_schema,
            file_path=final_source_path,
            online=True
        )

