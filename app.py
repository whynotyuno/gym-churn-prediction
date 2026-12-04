import logging
from contextlib import asynccontextmanager

import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn")
CHURN_THRESHOLD = 0.3


@asynccontextmanager
async def lifespan(app: FastAPI):
    m = CatBoostClassifier()
    m.load_model("model/catboost_churn.cbm")
    app.state.model = m
    yield


app = FastAPI(title="Gym Churn Prediction API", lifespan=lifespan)


class ClientData(BaseModel):
    gender: int = Field(ge=0, le=1)
    Near_Location: int = Field(ge=0, le=1)
    Partner: int = Field(ge=0, le=1)
    Promo_friends: int = Field(ge=0, le=1)
    Phone: int = Field(ge=0, le=1)
    Contract_period: int = Field(ge=1, le=24)
    Group_visits: int = Field(ge=0, le=1)
    Age: int = Field(ge=14, lt=100)
    Avg_additional_charges_total: float = Field(ge=0)
    Month_to_end_contract: float = Field(ge=0)
    Lifetime: int = Field(ge=0)
    Avg_class_frequency_total: float = Field(ge=0)
    Avg_class_frequency_current_month: float = Field(ge=0)


@app.post("/predict")
def predict_churn(client: ClientData) -> dict:
    df = pd.DataFrame([client.model_dump()])
    df["freq_diff"] = (
        df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]
    )
    proba = float(app.state.model.predict_proba(df)[0, 1])
    will_churn = proba >= CHURN_THRESHOLD
    logger.info(f"Prediction: proba={proba:.4f}, will_churn={proba >= CHURN_THRESHOLD}")
    return {"churn_probability": round(proba, 4), "will_churn": will_churn}


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}
