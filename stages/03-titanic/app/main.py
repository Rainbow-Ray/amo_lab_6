from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

MODEL_VERSION = "v3.0"
VARIANT = "titanic_fare"

app = FastAPI(title="Titanic Fare Prediction API", version=MODEL_VERSION)

try:
    model_data = joblib.load('model.pkl')
    model = model_data['model']
    expected_columns = model_data['columns']
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    model = None

class PassengerData(BaseModel):
    pclass: int
    sex: str
    age: float
    sibsp: int
    parch: int
    embarked: str = "S"

@app.get("/health")
def health() -> dict:
    if model is None:
        return {"status": "error", "message": "Model not loaded"}
    return {"status": "ok"}

@app.post("/predict")
def predict(data: PassengerData) -> dict:
    input_df = pd.DataFrame([data.model_dump()])
    
    input_df = pd.get_dummies(input_df, columns=['sex', 'embarked'])
    
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
            
    input_df = input_df[expected_columns]
    
    prediction = model.predict(input_df)[0]
    
    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "fare_estimate": round(float(prediction), 2)
    }