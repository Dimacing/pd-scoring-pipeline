import os
from typing import List, Union

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Credit Default Prediction API")

MODEL_PATH = os.getenv("MODEL_PATH", "models/credit_default_model.pkl")
model = joblib.load(MODEL_PATH)


class ClientData(BaseModel):
    LIMIT_BAL: float
    SEX: int
    EDUCATION: int
    MARRIAGE: int
    AGE: int
    PAY_0: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float


def _model_dump(obj: BaseModel) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj.dict()


@app.post("/predict")
def predict(data: Union[ClientData, List[ClientData]]):
    if isinstance(data, list):
        payload = [_model_dump(item) for item in data]
    else:
        payload = [_model_dump(data)]

    df = pd.DataFrame(payload)
    preds = model.predict(df)
    probs = model.predict_proba(df)[:, 1]

    results = [
        {
            "default_prediction": int(pred),
            "default_probability": float(prob),
        }
        for pred, prob in zip(preds, probs)
    ]

    if isinstance(data, list):
        return {"predictions": results}
    return results[0]


@app.get("/")
def read_root():
    return {"message": "Credit Default Prediction API is alive!"}
