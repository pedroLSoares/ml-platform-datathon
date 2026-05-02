from pydantic import BaseModel
from typing import List


class FeatureField(BaseModel):
    name: str
    dtype: str

# 2. O Payload principal da View
class FeatureViewRequest(BaseModel):
    name: str
    entity_name: str
    entity_join_key: str
    path: str
    schema_fields: List[FeatureField]
