
from pathlib import Path
from io import BytesIO

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from backend.services.model_trainer import ModelTrainer

app = FastAPI(title="AI Platform API")

trainer = ModelTrainer()
iris = load_iris()

FRONTEND_FILE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

uploaded_df = None
uploaded_model = None
uploaded_features = []


class PredictionRequest(BaseModel):
    features: list[float]


class UploadedTrainingRequest(BaseModel):
    target_column: str


@app.get("/")
def home():
    return FileResponse(FRONTEND_FILE)


@app.post("/train")
def train_model():
    result = trainer.train(iris.data, iris.target)

    return {
        "message": "Model trained successfully",
        "accuracy": result["accuracy"],
        "training_samples": result["training_samples"],
        "testing_samples": result["testing_samples"]
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if trainer.model is None:
        raise HTTPException(status_code=400, detail="Train the Iris model first")

    if len(request.features) != 4:
        raise HTTPException(status_code=400, detail="Enter exactly 4 measurements")

    prediction = trainer.predict([request.features])

    return {"prediction": iris.target_names[prediction[0]]}


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    global uploaded_df, uploaded_model, uploaded_features

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")

    contents = await file.read()

    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File must be smaller than 5 MB")

    try:
        df = pd.read_csv(BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this CSV file")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="Dataset needs at least 2 columns and some rows")

    uploaded_df = df
    uploaded_model = None
    uploaded_features = []

    return {
        "message": "Dataset uploaded successfully",
        "rows": len(df),
        "columns": df.columns.tolist(),
        "preview": df.head(5).astype(object).where(pd.notna(df.head(5)), None).to_dict(orient="records")
    }


@app.post("/train-uploaded")
def train_uploaded_dataset(request: UploadedTrainingRequest):
    global uploaded_model, uploaded_features

    if uploaded_df is None:
        raise HTTPException(status_code=400, detail="Upload a dataset first")

    if request.target_column not in uploaded_df.columns:
        raise HTTPException(status_code=400, detail="Select a valid target column")

    uploaded_features = [
        column for column in uploaded_df.select_dtypes(include="number").columns
        if column != request.target_column
    ]

    if not uploaded_features:
        raise HTTPException(
            status_code=400,
            detail="Dataset needs at least one numeric feature column"
        )

    clean_df = uploaded_df[uploaded_features + [request.target_column]].dropna()

    if len(clean_df) < 10:
        raise HTTPException(status_code=400, detail="At least 10 complete rows are required")

    X = clean_df[uploaded_features]
    y = clean_df[request.target_column]

    if y.nunique() < 2:
        raise HTTPException(status_code=400, detail="Target column must contain at least 2 different values")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    uploaded_model = DecisionTreeClassifier(random_state=42)
    uploaded_model.fit(X_train, y_train)

    predictions = uploaded_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return {
        "message": "Your dataset model has been trained",
        "accuracy": accuracy,
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "feature_columns": uploaded_features,
        "target_column": request.target_column
    }


@app.post("/predict-uploaded")
def predict_uploaded(request: PredictionRequest):
    if uploaded_model is None:
        raise HTTPException(status_code=400, detail="Train your uploaded dataset first")

    if len(request.features) != len(uploaded_features):
        raise HTTPException(
            status_code=400,
            detail=f"Enter exactly {len(uploaded_features)} feature values"
        )

    prediction = uploaded_model.predict([request.features])

    return {"prediction": str(prediction[0])}
