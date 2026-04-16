from pydantic import BaseModel


# --- Modelos de Dados (Pydantic) ---
class TrainRequest(BaseModel):
    model_type: str = "lightgbm"
    params: dict = {"n_estimators": 100, "learning_rate": 0.05}
    data_version: str = "latest"
    test_size: float = 0.2
