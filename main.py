import os

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from export_data import get_preprocessor
from model import MushroomClassifier

app = FastAPI(title="Mushroom Classifier API")

MUSHROOM_CLASSES = ["edible", "poisonous"]
MODEL_PATH = "mushroom_classifier.pth"
STATIC_DIR = "static"

preprocessor, feature_columns, input_dim = get_preprocessor()
model = None

if preprocessor is not None and os.path.exists(MODEL_PATH):
    model = MushroomClassifier(input_dim)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    print(f"Model başarıyla yüklendi: {MODEL_PATH}")
else:
    if preprocessor is None:
        print("UYARI: Veri dosyası bulunamadı: mushrooms.csv")
    if not os.path.exists(MODEL_PATH):
        print(f"UYARI: Model dosyası bulunamadı: {MODEL_PATH}")
    print("Lütfen modeli eğitip kaydedin.")


# Request model
class MushroomFeatures(BaseModel):
    cap_shape: str = Field(..., alias="cap-shape", description="Cap shape code")
    cap_surface: str = Field(..., alias="cap-surface", description="Cap surface code")
    cap_color: str = Field(..., alias="cap-color", description="Cap color code")
    bruises: str = Field(..., description="Bruises (t/f)")
    odor: str = Field(..., description="Odor code")
    gill_attachment: str = Field(..., alias="gill-attachment", description="Gill attachment code")
    gill_spacing: str = Field(..., alias="gill-spacing", description="Gill spacing code")
    gill_size: str = Field(..., alias="gill-size", description="Gill size code")
    gill_color: str = Field(..., alias="gill-color", description="Gill color code")
    stalk_shape: str = Field(..., alias="stalk-shape", description="Stalk shape code")
    stalk_root: str = Field(..., alias="stalk-root", description="Stalk root code")
    stalk_surface_above_ring: str = Field(
        ...,
        alias="stalk-surface-above-ring",
        description="Stalk surface above ring code",
    )
    stalk_surface_below_ring: str = Field(
        ...,
        alias="stalk-surface-below-ring",
        description="Stalk surface below ring code",
    )
    stalk_color_above_ring: str = Field(
        ...,
        alias="stalk-color-above-ring",
        description="Stalk color above ring code",
    )
    stalk_color_below_ring: str = Field(
        ...,
        alias="stalk-color-below-ring",
        description="Stalk color below ring code",
    )
    veil_type: str = Field(..., alias="veil-type", description="Veil type code")
    veil_color: str = Field(..., alias="veil-color", description="Veil color code")
    ring_number: str = Field(..., alias="ring-number", description="Ring number code")
    ring_type: str = Field(..., alias="ring-type", description="Ring type code")
    spore_print_color: str = Field(..., alias="spore-print-color", description="Spore print color code")
    population: str = Field(..., description="Population code")
    habitat: str = Field(..., description="Habitat code")

    class Config:
        allow_population_by_field_name = True
        schema_extra = {
            "example": {
                "cap-shape": "x",
                "cap-surface": "s",
                "cap-color": "n",
                "bruises": "t",
                "odor": "p",
                "gill-attachment": "f",
                "gill-spacing": "c",
                "gill-size": "n",
                "gill-color": "k",
                "stalk-shape": "e",
                "stalk-root": "e",
                "stalk-surface-above-ring": "s",
                "stalk-surface-below-ring": "s",
                "stalk-color-above-ring": "w",
                "stalk-color-below-ring": "w",
                "veil-type": "p",
                "veil-color": "w",
                "ring-number": "o",
                "ring-type": "p",
                "spore-print-color": "k",
                "population": "s",
                "habitat": "u",
            }
        }


# Response model
class PredictionResponse(BaseModel):
    prediction: str
    class_id: int
    probabilities: dict
    confidence: float


@app.get("/")
async def read_root():
    """Ana sayfa - frontend'i döndürür"""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Mushroom classifier API"}


@app.get("/health")
async def health_check():
    """API sağlık kontrolü"""
    model_loaded = model is not None
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "preprocessor_loaded": preprocessor is not None,
        "data_loaded": preprocessor is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: MushroomFeatures):
    """
    Mantar türünü tahmin eder
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Model henüz yüklenmedi. Lütfen modeli eğitip kaydedin.",
        )

    try:
        payload = features.dict(by_alias=True)
        input_df = pd.DataFrame([[payload[column] for column in feature_columns]], columns=feature_columns)
        encoded = preprocessor.transform(input_df)
        input_data = torch.tensor(encoded, dtype=torch.float32)

        with torch.inference_mode():
            logit = model(input_data).squeeze(1)
            prob_poisonous = torch.sigmoid(logit)[0].item()

        class_id = 1 if prob_poisonous >= 0.5 else 0
        prob_dict = {
            MUSHROOM_CLASSES[0]: round((1 - prob_poisonous) * 100, 2),
            MUSHROOM_CLASSES[1]: round(prob_poisonous * 100, 2),
        }
        confidence = max(prob_dict.values())

        return PredictionResponse(
            prediction=MUSHROOM_CLASSES[class_id],
            class_id=class_id,
            probabilities=prob_dict,
            confidence=round(confidence, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin hatası: {str(e)}")


# Static dosyaları serve et
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
