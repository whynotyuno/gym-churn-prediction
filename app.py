from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from catboost import CatBoostClassifier

app = FastAPI()
model = CatBoostClassifier()
model.load_model("model/catboost_churn.cbm")


class ClientData(BaseModel):
    gender: int
    Near_Location: int
    Partner: int
    Promo_friends: int
    Phone: int
    Contract_period: int
    Group_visits: int
    Age: int
    Avg_additional_charges_total: float
    Month_to_end_contract: float
    Lifetime: int
    Avg_class_frequency_total: float
    Avg_class_frequency_current_month: float


@app.post("/predict")
def predict_churn(client: ClientData) -> dict:
    df = pd.DataFrame([client.model_dump()])  
    df["freq_diff"] = (
        df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]
    )
    proba = float(model.predict_proba(df)[0, 1])
    return {"churn_probability": round(proba, 4), "will_churn": proba >= 0.5}
