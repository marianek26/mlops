import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
model = None


@asynccontextmanager
async def lifespan(app):
    # при старте просто загружаем готовый Pipeline, обучения тут нет
    global model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    yield


app = FastAPI(lifespan=lifespan)


class PredictRequest(BaseModel):
    data: dict  # признаки одного объекта: {"название колонки": значение}


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    # колонки, которые не передали, будут пустыми, их заполнит imputer
    columns = list(model.feature_names_in_)
    row = pd.DataFrame([request.data]).reindex(columns=columns)
    prediction = model.predict(row)[0]
    return {"prediction": float(prediction)}
