from fastapi import FastAPI
from pydantic import BaseModel
from backend.routes import router

app = FastAPI(title="AeroTwin Backend")
app.include_router(router)


class PredictionRequest(BaseModel):
    inlet_temperature: float
    cooling_temperature: float
    distance: float


@app.get("/")
def home():
    return {"message": "AeroTwin Backend is running!"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_temperature(data: PredictionRequest):
    # Temporary baseline formula for API testing only
    temperature = (
        data.inlet_temperature
        - (data.inlet_temperature - data.cooling_temperature)
        * (data.distance / 100)
    )

    return {
        "predicted_temperature": round(temperature, 2),
        "note": "Demo baseline prediction, not a trained PINN model."
    }
