# Insurance Premium Category Prediction System

A full-stack Machine Learning project that predicts the **insurance premium category**
(**Low / Medium / High**) based on user demographic, lifestyle, and location data.

The system is built using:
- **FastAPI** for model serving
- **scikit-learn** for ML modeling
- **Pydantic v2** for robust input validation and feature computation
- **Streamlit** for an interactive frontend UI

---

## 🚀 Project Overview

Insurance premium costs depend on multiple factors such as age, BMI, lifestyle habits,
income, occupation, and city tier.

This project:
- engineers meaningful features from raw user inputs
- uses a trained **RandomForestClassifier**
- exposes predictions via a REST API
- provides confidence scores and class probabilities

---

## 🧠 Key ML & Engineering Highlights

### 🔹 Feature Engineering (Domain-Driven)
The model does **not** rely on raw inputs directly. Instead, it derives:

- **BMI** from height & weight
- **Age Group** (`young`, `adult`, `middle_aged`, `senior`)
- **Lifestyle Risk** (`low`, `medium`, `high`)
- **City Tier** (Tier-1 / Tier-2 / Tier-3 cities)

These transformations significantly improve interpretability and performance.

---

### 🔹 Pydantic Computed Fields (Advanced Usage)
Feature engineering logic is **replicated safely at inference time** using
`@computed_field` in Pydantic models, ensuring:

- training ↔ inference feature parity
- clean API contracts
- zero feature leakage

This is an industry-grade pattern.

---

### 🔹 ML Pipeline
- OneHotEncoding for categorical features
- Numeric passthrough for continuous features
- End-to-end `Pipeline` object serialized as `model.pkl`

---

## 🏗️ System Architecture

Streamlit UI
↓
FastAPI Backend
↓
ML Pipeline (Preprocessing + Model)
---

## 📂 Project Structure
insurance_premium_prediction_model/
├── .gitignore
├── README.md
├── insurance.csv
├── fastapi_ml_model.ipynb
│
├── frontend/
│ ├── app.py
│ └── requirements.txt
│
└── insurance-premium-prediction/
├── app.py
├── requirements.txt
│
├── config/
│ └── city_tier.py
│
├── schema/
│ ├── user_input.py
│ └── prediction_response.py
│
├── model/
│ ├── preprocess.py
│ └── model.pkl
│
└── venv/ (ignored)

---

## ⚙️ Tech Stack

### Backend
- Python
- FastAPI
- Pydantic (v2)
- scikit-learn
- pandas, numpy
- Uvicorn

### Frontend
- Streamlit
- Requests

---

## 📡 API Endpoints

### `GET /`

Health welcome endpoint.

**Response:**
```
Welcome message
```

---

### `GET /health`

Machine-readable health check endpoint.

**Response:**
```json
{
  "status": "OK",
  "version": "1.0.0",
  "model_loaded": true
}
```

---

### `POST /predict`

Predict insurance premium category based on user data.

**Request Body:**
```json
{
  "age": 30,
  "weight": 65,
  "height": 1.7,
  "income_lpa": 10,
  "smoker": false,
  "city": "Mumbai",
  "occupation": "private_job"
}
```

**Response:**
```json
{
  "predicted_category": "Medium",
  "confidence": 0.84,
  "class_probabilities": {
    "Low": 0.05,
    "Medium": 0.84,
    "High": 0.11
  }
}
```

**Parameters:**

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `age` | integer | Age in years | `30` |
| `weight` | float | Weight in kg | `65` |
| `height` | float | Height in meters | `1.7` |
| `income_lpa` | float | Annual income in lakhs | `10` |
| `smoker` | boolean | Smoking status | `false` |
| `city` | string | City of residence | `"Mumbai"` |
| `occupation` | string | Occupation type | `"private_job"` |

## 📊 Model Details

- **Algorithm:** RandomForestClassifier
- **Preprocessing:** ColumnTransformer + OneHotEncoder
- **Serialization:** pickle
- **Model Artifact:** `model/model.pkl`
- **Categories:** Low, Medium, High

## 🚀 Installation
```bash

git clone <repository-url>


cd <project-directory>

pip install -r requirements.txt
```

## 💻 Usage

### Starting the Server
```bash
python app.py
```
The API will be available at `http://localhost:5000`

### Example Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 30,
    "weight": 65,
    "height": 1.7,
    "income_lpa": 10,
    "smoker": false,
    "city": "Mumbai",
    "occupation": "private_job"
  }'
```

