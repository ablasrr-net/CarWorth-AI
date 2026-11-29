"""Schémas Pydantic pour les entrées et sorties de l'API CarWorth."""

from pydantic import BaseModel, Field


class VehicleInput(BaseModel):
    """Informations lisibles sur un véhicule à estimer.

    Les noms de marque, modèle, carburant, etc. sont envoyés tels quels;
    predictor.py les convertit avec les correspondances apprises.
    """

    brand: str = Field(..., min_length=1, description="Marque, par ex. Peugeot")
    model: str = Field(..., min_length=1, description="Modèle du véhicule")
    condition: str = Field(..., min_length=1, description="État du véhicule")
    mileage: float = Field(..., ge=0, description="Kilométrage en km")
    gearbox: str = Field(..., min_length=1, description="Type de boîte de vitesses")
    fuel: str = Field(..., min_length=1, description="Type de carburant")
    number_of_doors: int = Field(..., ge=2, le=6, description="Nombre de portes")
    origin: str = Field(..., min_length=1, description="Origine du véhicule")
    first_owner: str = Field(..., min_length=1, description="Premier propriétaire (Yes/No)")
    location: str = Field(..., min_length=1, description="Ville ou lieu")
    sector: str = Field(..., min_length=1, description="Région ou secteur")
    year: int = Field(..., ge=1990, le=2026, description="Année de mise en circulation")
    fiscal_power: str | float | None = Field(
        default=None, description="Puissance fiscale, par ex. '9 CV'"
    )
    equipment: list[str] = Field(
        default_factory=list,
        description="Équipements, par ex. ['ABS', 'Airbags']",
    )


class PredictionResponse(BaseModel):
    """Prix prédit, exprimé en dirhams marocains (MAD)."""

    predicted_price: float = Field(..., description="Prix estimé en MAD")
    currency: str = "MAD"
    model: str = "XGBoost"


class HealthResponse(BaseModel):
    status: str
    model: str


class CategoryOptionsResponse(BaseModel):
    """Libellés disponibles pour remplir les listes du formulaire React."""

    categories: dict[str, list[str]]
    equipment: list[str]
