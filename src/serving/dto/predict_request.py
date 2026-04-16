from pydantic import BaseModel, Field
from typing import Optional

class PredictRequest(BaseModel):
    features: list = Field(..., example=[[0.1, -1.2, 0.5, 1.1, ...]])
    model_version: Optional[str] = Field(default="latest", description="Versão específica ou 'latest'")