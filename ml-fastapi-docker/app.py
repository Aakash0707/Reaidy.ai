from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="ML Model API")

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

class InputData(BaseModel):
    features: list

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: InputData):
    X = np.array(data.features).reshape(1, -1)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X).max()

    return {
        "prediction": int(pred),
        "confidence": float(prob)
    }
