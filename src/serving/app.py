import logging
from fastapi import FastAPI, BackgroundTasks, HTTPException
from src.serving.dto.train_request import TrainRequest
from src.serving.dto.predict_request import PredictRequest
import pandas as pd


from src.models.train import train_and_log
from src.serving.handlers.model_handler import MODEL_MAP, MODEL_NAME, run_training_task, get_production_model


COLUMNS = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
]


app = FastAPI(title="Fraud Detection ML Platform")

logger = logging.getLogger(__name__)



@app.get("/ping")
async def train_model():
    return {
        "message": "Pong!"
    }

@app.post("/train")
async def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    if req.model_type not in MODEL_MAP:
        raise HTTPException(status_code=400, detail="Modelo inválido")
    
    background_tasks.add_task(run_training_task, req)
    
    return {
        "message": "Treinamento iniciado em background",
        "dataset_version": req.data_version,
        "model": req.model_type
    }

@app.post("/predict")
async def predict(req: PredictRequest):
    try:
        model = get_production_model(req.model_version)
        
        df_input = pd.DataFrame(req.features, columns=COLUMNS)
        predictions = model["executor"].predict(df_input)

        return {
            "predictions": predictions.tolist(),
            "model_info": {
                "name": MODEL_NAME,
                "version": model["version"]
            },
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(status_code=500, detail="Erro ao processar predição.")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)