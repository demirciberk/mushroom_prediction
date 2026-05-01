# 🍄 Mushroom Species Identification API

A deep learning-powered FastAPI service for classifying mushrooms based on their physical characteristics. This project demonstrates how to train and deploy a neural network model for binary classification with a real-time web interface.

## 🚀 Features

- **Deep Learning Model**: Uses a PyTorch neural network trained on the mushroom dataset
- **FastAPI Backend**: High-performance API with automatic interactive documentation (Swagger UI)
- **Frontend Interface**: User-friendly HTML form for entering mushroom features
- **Real-time Prediction**: Instant classification with confidence scores
- **Interactive UI**: "Fill Example" button to auto-populate with valid data
- **Health Monitoring**: `/health` endpoint for monitoring service status

## 📂 Project Structure

```
mushroom_project/
├── static/
│   ├── index.html            # 🎨 Frontend HTML interface
│   └── style.css             # 🎨 Frontend CSS styling
├── models/
│   └── best_mushroom_model.pth  # 🧠 Trained PyTorch model
├── data/
│   └── mushrooms.csv          # 📊 Mushroom dataset
├── main.py                   # 🚀 FastAPI application
├── train_model.py            # 🏋️ Model training script
├── export_data.py            # 📦 Data preprocessing utilities
├── requirements.txt          # 📋 Python dependencies
└── README.md                 # 📖 Project documentation
```

## 🛠️ Setup & Installation

### Prerequisites

- Python 3.7+
- pip (Python package installer)

### Installation Steps

1. **Clone the repository** (or download the files)

2. **Navigate to the project directory**
   ```bash
   cd mushroom_project
   ```

3. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   # source venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🏋️ Training the Model

Before running the API, you need to train the deep learning model:

```bash
python train_model.py
```

This script will:
1. Load the `data/mushrooms.csv` file
2. Preprocess the data using one-hot encoding
3. Train a neural network model
4. Save the trained model to `models/best_mushroom_model.pth`
5. Print evaluation metrics (accuracy, precision, recall, F1-score)

## 🚀 Running the API

Once the model is trained, start the FastAPI server:

```bash
python main.py
```

The server will start on `http://localhost:8000`.

## 🌐 Accessing the Interface

Open your web browser and go to:

- **[http://localhost:8000](http://localhost:8000)** - Mushroom Classifier Interface
- **[http://localhost:8000/docs](http://localhost:8000/docs)** - Interactive API Documentation (Swagger UI)

### Using the Interface

1. Enter mushroom features in the input fields
2. Click **"Classify Mushroom"** to get a prediction
3. Use the **"Fill Example Data"** button to auto-populate with valid data

## 🧪 API Endpoints

### `GET /`
Returns the main HTML interface for mushroom classification.

### `GET /health`
Checks the status of the API and model.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "data_loaded": true
}
```

### `POST /predict`
Predicts mushroom edibility based on features.

**Request Body:**
```json
{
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
  "habitat": "u"
}
```

**Response:**
```json
{
  "prediction": "poisonous",
  "class_id": 1,
  "probabilities": {
    "edible": 12.45,
    "poisonous": 87.55
  },
  "confidence": 87.55
}
```

## 📊 Mushroom Features

The dataset contains 23 features describing mushroom characteristics:

| Feature | Description |
|---------|-------------|
| `cap-shape` | 5 categories (b, c, x, f, s, p) |
| `cap-surface` | 4 categories (f, g, y, s) |
| `cap-color` | 10 categories (n, b, c, g, r, p, u, e, w, y) |
| `bruises` | 2 categories (t, f) |
| `odor` | 9 categories (a, l, c, y, f, m, n, p, s) |
| `gill-attachment` | 2 categories (f, a) |
| `gill-spacing` | 3 categories (c, w, d) |
| `gill-size` | 2 categories (n, b) |
| `gill-color` | 10 categories (k, n, b, h, w, y, g, p, u, e) |
| `stalk-shape` | 2 categories (e, t) |
| `stalk-root` | 5 categories (e, c, b, r, ?) |
| `stalk-surface-above-ring` | 4 categories (f, g, y, s) |
| `stalk-surface-below-ring` | 4 categories (f, g, y, s) |
| `stalk-color-above-ring` | 9 categories (n, b, c, g, o, p, e, w, y) |
| `stalk-color-below-ring` | 9 categories (n, b, c, g, o, p, e, w, y) |
| `veil-type` | 2 categories (p, u) |
| `veil-color` | 4 categories (n, o, w, y) |
| `ring-number` | 3 categories (n, o, t) |
| `ring-type` | 5 categories (p, c, l, n, s) |
| `spore-print-color` | 9 categories (k, n, b, h, r, o, u, w, y) |
| `population` | 6 categories (a, c, n, s, v, y) |
| `habitat` | 7 categories (l, m, u, p, g, w, y) |

## 🏗️ Technical Details

### Backend
- Built with **FastAPI** (ASGI framework)
- Uses **uvicorn** as the ASGI server
- Automatic JSON schema validation and serialization
- Interactive API documentation at `/docs`

### Machine Learning
- **Model Type**: Feedforward Neural Network
- **Framework**: PyTorch
- **Architecture**:
  - Input Layer (120 neurons)
  - Hidden Layer 1 (64 neurons, ReLU)
  - Hidden Layer 2 (32 neurons, ReLU)
  - Dropout (0.2)
  - Output Layer (1 neuron, Sigmoid)
- **Loss Function**: Binary Cross-Entropy (B
