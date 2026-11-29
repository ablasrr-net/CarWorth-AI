
"""Chargement du modèle XGBoost et prédiction du prix."""

from pathlib import Path
from functools import lru_cache
from typing import Mapping

import joblib
import pandas as pd

from features_fix import fix_columns, apply_encoder


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_xgb.pkl"
ENCODER_PATH = BASE_DIR / "encoder_location_sector_xgb.pkl"
FEATURES_PATH = BASE_DIR / "X_train.csv"
CATEGORY_MAPPINGS_PATH = BASE_DIR / "category_mappings.pkl"
FEATURE_MEDIANS_PATH = BASE_DIR / "feature_medians.pkl"


@lru_cache(maxsize=1)
def load_artifacts():
    """Charge les artefacts une seule fois."""

    paths = [
        MODEL_PATH,
        ENCODER_PATH,
        FEATURES_PATH,
        CATEGORY_MAPPINGS_PATH,
        FEATURE_MEDIANS_PATH,
    ]

    missing = [p.name for p in paths if not p.exists()]

    if missing:
        raise FileNotFoundError(
            f"Artefacts manquants : {', '.join(missing)}"
        )

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    category_mappings = joblib.load(CATEGORY_MAPPINGS_PATH)
    feature_medians = joblib.load(FEATURE_MEDIANS_PATH)

    feature_columns = pd.read_csv(
        FEATURES_PATH, nrows=0
    ).columns.tolist()

    return model, encoder, feature_columns, category_mappings, feature_medians


def prepare_input(vehicle: Mapping) -> pd.DataFrame:
    """Transforme les données reçues au format attendu par XGBoost."""

    model, encoder, feature_columns, category_mappings, feature_medians = load_artifacts()

    if not isinstance(vehicle, Mapping):
        raise TypeError("Les données du véhicule doivent être un dictionnaire.")

    frame = pd.DataFrame([dict(vehicle)])

    # Accepter une liste de noms d'équipements (ex. ["ABS", "Airbags"])
    # et la convertir en indicateurs Equipment_* comme dans X_train.csv.
    if "Equipment" in frame.columns:
        equipment_columns = [
            col for col in feature_columns if col.startswith("Equipment_")
        ]
        selected = frame.pop("Equipment").iloc[0]
        if not isinstance(selected, (list, tuple, set)):
            raise TypeError("Equipment doit être une liste de noms d'équipements.")
        selected = {str(item) for item in selected}
        for col in equipment_columns:
            frame[col] = int(col.removeprefix("Equipment_") in selected)

    # Convertir les catégories lisibles en codes appris au prétraitement.
    # Les colonnes déjà numériques sont considérées comme déjà encodées.
    for col, mapping in category_mappings.items():
        if col in frame.columns and not pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = frame[col].map(
                lambda value: mapping.get(str(value), -1)
                if pd.notna(value)
                else mapping.get("Inconnu", -1)
            )

    # Ajouter les équipements absents
    equipment_columns = [
        col for col in feature_columns
        if col.startswith("Equipment_")
    ]

    for col in equipment_columns:
        if col not in frame.columns:
            frame[col] = 0

    # Vérifier les colonnes obligatoires
    missing = [
        col for col in feature_columns
        if col not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Colonnes manquantes : " + ", ".join(missing)
        )

    # Respecter l'ordre exact des features
    frame = frame[feature_columns]

    # Reproduire le prétraitement de train_xgb.py
    frame = fix_columns(frame)
    frame = apply_encoder(frame, encoder)

    # Convertir les colonnes en valeurs numériques
    frame = frame.apply(pd.to_numeric, errors="coerce")

    # Appliquer les mêmes médianes enregistrées pendant le prétraitement.
    frame = frame.replace([float("inf"), float("-inf")], float("nan"))
    frame = frame.fillna(feature_medians).fillna(0)

    return frame


def predict_price(vehicle: Mapping) -> float:
    """Retourne le prix estimé dans la devise d'origine."""

    model, encoder, feature_columns, _, _ = load_artifacts()

    prepared = prepare_input(vehicle)

    prediction = model.predict(prepared)

    # Annuler la division par 10 appliquée à y_train
    return float(prediction[0] * 10)
