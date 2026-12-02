import os, time, uuid
from pathlib import Path
from typing import Any
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from fuel_ml.monitor import get_prediction_logger, log_prediction_request

MODEL_PATH = Path(os.getenv('FUEL_MODEL_PATH', 'artifacts/model_champion.joblib'))
MODEL_VERSION = os.getenv('FUEL_MODEL_VERSION', 'v1')
PRED_LOG_PATH = Path(os.getenv('FUEL_PRED_LOG', 'logs/predictions.jsonl'))

app = FastAPI(title='MP206 Fuel Station Daily Sales API')
pred_logger = get_prediction_logger(log_file=PRED_LOG_PATH)

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    highway_distance_km: float = Field(...)
    nearby_pumps: int = Field(...)
    price_rs: float = Field(...)
    trucks_passing: int = Field(..., le=3500)
    temp_c: float = Field(..., ge=2.5)
    staff: int = Field(...)
    ownership: str = Field(...)
    zone: str = Field(...)

def _load_model() -> Any:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f'Model not found at {MODEL_PATH}')
    return joblib.load(MODEL_PATH)

@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}

@app.post('/predict')
def predict(payload: PredictRequest) -> dict[str, Any]:
    model = _load_model()
    req_id = str(uuid.uuid4())
    start = time.perf_counter()
    feats = payload.model_dump()
    try:
        pred_raw = model.predict(pd.DataFrame([feats]))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Prediction error: {exc}') from exc
    lat_ms = (time.perf_counter() - start) * 1000.0
    pred_val = float(pred_raw[0])
    log_prediction_request(pred_logger, model_version=MODEL_VERSION, features=feats, prediction=pred_val, request_id=req_id, latency_ms=lat_ms)
    return {'request_id': req_id, 'model_version': MODEL_VERSION, 'litres_per_day': pred_val}
