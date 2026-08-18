from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
import pandas as pd
import pickle

app = FastAPI(title="Bank Customer Churn Prediction API")

# Load model and columns at startup
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("models/model_columns.pkl", "rb") as f:
    model_columns = pickle.load(f)


class ChurnRequest(BaseModel):
    Geography: str
    Gender: Literal["Male", "Female"]
    Age: int = Field(gt=0, lt=120)
    CreditScore: int
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    EstimatedSalary: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Geography": "France",
                "Gender": "Female",
                "Age": 42,
                "CreditScore": 600,
                "Tenure": 3,
                "Balance": 0.0,
                "EstimatedSalary": 50000,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
            }
        }
    )


class ChurnResponse(BaseModel):
    prediction: Literal[0, 1]
    prediction_label: Literal["Will Stay", "Will Churn"]


@app.post("/predict", response_model=ChurnResponse)
def predict(data: ChurnRequest) -> ChurnResponse:
    # Convert validated request into the model's expected column order
    df = pd.DataFrame([data.model_dump()])
    for col in model_columns:
        if col not in df:
            df[col] = 0
    df = df[model_columns]

    pred = int(model.predict(df)[0])
    return ChurnResponse(
        prediction=pred,
        prediction_label="Will Churn" if pred == 1 else "Will Stay",
    )
