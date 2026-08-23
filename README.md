# Mushroom Classifier

FastAPI service that uses a PyTorch feedforward neural network to classify mushrooms as edible or poisonous from their physical characteristics.

## Stack

- PyTorch
- FastAPI
- scikit-learn preprocessing
- Static HTML/CSS/JavaScript frontend

## Flow

Mushroom features → preprocessing → PyTorch classifier → FastAPI prediction endpoint → web interface.

## Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The API runs at `http://localhost:8000`. Open `/` for the interface, `/docs` for Swagger UI, and `/health` for service status.

The trained model is loaded from `mushroom_classifier.pth`; preprocessing and feature definitions come from `export_data.py` and `mushrooms.csv`.

## API

`POST /predict` accepts the mushroom feature fields documented in the generated OpenAPI schema and returns the predicted class, probabilities, and confidence.
