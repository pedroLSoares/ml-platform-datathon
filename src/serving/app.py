import logging
from fastapi import FastAPI, BackgroundTasks, HTTPException
from src.serving.dto.train_request import TrainRequest
from src.serving.dto.predict_request import PredictRequest
from src.serving.schema import EXPECTED_COLUMNS
from src.serving.handlers.model_handler import MODEL_MAP, MODEL_NAME, run_training_task, get_production_model

app = FastAPI(title="Fraud Detection ML Platform")

logger = logging.getLogger(__name__)



@app.get("/ping")
async def ping():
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
        missing_cols = set(EXPECTED_COLUMNS) - set(df_input.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing columns in input: {list(missing_cols)}"
            )
        
        df_input = df_input[EXPECTED_COLUMNS]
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