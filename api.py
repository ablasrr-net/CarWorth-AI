"""API HTTP de prédiction du prix des véhicules CarWorth.

Lancer depuis le dossier backend :
    python -m uvicorn api:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from predictor import load_artifacts, predict_price
from S_chemas import (
    CategoryOptionsResponse,
    HealthResponse,
    PredictionResponse,
    VehicleInput,
)
from chatbot import router as chatbot_router


app = FastAPI(
    title="CarWorth API",
    description="Estimation du prix d'un véhicule d'occasion avec le modèle XGBoost.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1):517[0-9]+$",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(chatbot_router)


@app.get("/health", response_model=HealthResponse, tags=["État"])
def health_check():
    """Vérifie que les fichiers nécessaires au modèle sont disponibles."""
    try:
        load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(status="ok", model="XGBoost")


@app.get("/options", response_model=CategoryOptionsResponse, tags=["Formulaire"])
def get_options():
    """Renvoie les choix de catégories appris, pour éviter les libellés invalides."""
    base_dir = Path(__file__).resolve().parent
    mappings_path = base_dir / "category_mappings.pkl"
    features_path = base_dir / "X_train.csv"
    missing = [path.name for path in (mappings_path, features_path) if not path.exists()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Fichiers des options manquants : " + ", ".join(missing),
        )

    category_mappings = joblib.load(mappings_path)
    feature_columns = pd.read_csv(features_path, nrows=0).columns.tolist()

    categories = {
        name: sorted(mapping.keys())
        for name, mapping in category_mappings.items()
    }
    equipment = sorted(
        col.removeprefix("Equipment_")
        for col in feature_columns
        if col.startswith("Equipment_")
    )
    return CategoryOptionsResponse(categories=categories, equipment=equipment)


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
def predict(vehicle: VehicleInput):
    """Prédit le prix à partir des caractéristiques lisibles du véhicule."""
    try:
        values = {
            "Brand": vehicle.brand,
            "Model": vehicle.model,
            "Condition": vehicle.condition,
            "Mileage": vehicle.mileage,
            "Gearbox": vehicle.gearbox,
            "Fiscal Power": vehicle.fiscal_power,
            "Fuel": vehicle.fuel,
            "Number of Doors": vehicle.number_of_doors,
            "Origin": vehicle.origin,
            "First Owner": vehicle.first_owner,
            "Location": vehicle.location,
            "Sector": vehicle.sector,
        }
        # Le jeu d'entraînement utilise Age plutôt que Year.
        values["Age"] = 2026 - vehicle.year
        values["Equipment"] = vehicle.equipment
        price = predict_price(values)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PredictionResponse(predicted_price=price)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
