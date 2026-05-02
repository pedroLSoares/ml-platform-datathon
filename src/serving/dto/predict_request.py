from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class PredictRequest(BaseModel):
    features: List[Dict[str, Any]]
    model_version: Optional[str] = "latest"
