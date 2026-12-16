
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


class MentorQuestion(BaseModel):
    question: str


mentor_knowledge = [
    {
        "keywords": ["hello", "hi", "hey"],
        "answer": "Hello! I am your AI Robot Mentor. Ask me anything about Artificial Intelligence and Machine Learning."
    },
    {
        "keywords": ["artificial intelligence", "what is ai", "ai"],
        "answer": "Artificial Intelligence is a field of computer science that focuses on creating machines that can perform tasks which normally require human intelligence."
    },
    {
        "keywords": ["machine learning", "what is ml"],
        "answer": "Machine Learning is a part of Artificial Intelligence. It allows computers to learn patterns from data and make predictions without being explicitly programmed for every task."
    },
    {
        "keywords": ["dataset", "data set"],
        "answer": "A dataset is a collection of data used to train and test a machine learning model. It can contain numbers, text, images, or other information."
    },
    {
        "keywords": ["feature", "features"],
        "answer": "Features are the input values given to a machine learning model. For example, study hours and attendance can be features in a student result prediction model."
    },
    {
        "keywords": ["target", "label", "labels"],
        "answer": "The target is the output that a machine learning model tries to predict. For example, Pass or Fail can be the target in a student result prediction dataset."
    },
    {
        "keywords": ["training", "train model", "model training"],
        "answer": "Training is the process in which a machine learning model learns patterns from examples in a dataset."
    },
    {
        "keywords": ["testing", "test data"],
        "answer": "Testing means checking how well a trained model performs on data that it did not use during training."
    },
    {
        "keywords": ["accuracy"],
        "answer": "Accuracy measures how many predictions a model got correct out of all predictions. Accuracy alone may not fully describe model performance, especially when classes are imbalanced."
    },
    {
        "keywords": ["prediction", "predict"],
        "answer": "Prediction is the output produced by a trained machine learning model when it receives new input data."
    },
    {
        "keywords": ["overfitting", "over fitting"],
        "answer": "Overfitting happens when a model learns the training examples too closely, including noise. It may perform well on training data but poorly on new data."
    },
    {
        "keywords": ["decision tree"],
        "answer": "A Decision Tree is a machine learning algorithm that makes decisions using a tree-like structure of questions and conditions."
    },
    {
        "keywords": ["classification"],
        "answer": "Classification is a machine learning task where a model predicts a category or class, such as Pass or Fail."
    },
    {
        "keywords": ["virtual lab", "simulation"],
        "answer": "The Virtual AI Lab helps learners understand the stages of machine learning through visual demonstrations, from preparing data to making predictions."
    },
    {
        "keywords": ["thank you", "thanks"],
        "answer": "You're welcome! Keep learning and experimenting with AI."
    }
]


def get_mentor_answer(question):
    normalized = " ".join(
        question.lower()
        .replace("?", " ")
        .replace("!", " ")
        .replace(".", " ")
        .split()
    )

    for item in mentor_knowledge:
        for keyword in item["keywords"]:
            if keyword in normalized:
                return item["answer"]

    return (
        "That is an interesting question! I am still learning to answer "
        "more topics. Try asking me about AI, Machine Learning, datasets, "
        "features, training, testing, accuracy, prediction, or overfitting."
    )


@app.get("/")
def home():
    if not FRONTEND_FILE.exists():
        raise HTTPException(status_code=500, detail="Frontend file not found")

    return FileResponse(FRONTEND_FILE)


@app.post("/mentor-chat")
def mentor_chat(request: MentorQuestion):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question")

    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Question must be under 500 characters")

    answer = get_mentor_answer(question)

    return {"answer": answer}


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

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")

    contents = await file.read()

    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File must be smaller than 5 MB")

    try:
        df = pd.read_csv(BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this CSV file")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset needs at least 2 columns and some rows"
        )

    uploaded_df = df
    uploaded_model = None
    uploaded_features = []

    preview = df.head(5).astype(object).where(pd.notna(df.head(5)), None)

    return {
        "message": "Dataset uploaded successfully",
        "rows": len(df),
        "columns": df.columns.tolist(),
        "preview": preview.to_dict(orient="records")
    }


@app.post("/train-uploaded")
def train_uploaded_dataset(request: UploadedTrainingRequest):
    global uploaded_model, uploaded_features

    if uploaded_df is None:
        raise HTTPException(status_code=400, detail="Upload a dataset first")

    if request.target_column not in uploaded_df.columns:
        raise HTTPException(status_code=400, detail="Select a valid target column")

    uploaded_features = [
        column
        for column in uploaded_df.select_dtypes(include="number").columns
        if column != request.target_column
    ]

    if not uploaded_features:
        raise HTTPException(
            status_code=400,
            detail="Dataset needs at least one numeric feature column"
        )

    clean_df = uploaded_df[uploaded_features + [request.target_column]].dropna()

    if len(clean_df) < 10:
        raise HTTPException(
            status_code=400,
            detail="At least 10 complete rows are required"
        )

    X = clean_df[uploaded_features]
    y = clean_df[request.target_column]

    if y.nunique() < 2:
        raise HTTPException(
            status_code=400,
            detail="Target column must contain at least 2 different values"
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        new_model = DecisionTreeClassifier(random_state=42)
        new_model.fit(X_train, y_train)

        predictions = new_model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))

    uploaded_model = new_model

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
        raise HTTPException(
            status_code=400,
            detail="Train your uploaded dataset first"
        )

    if len(request.features) != len(uploaded_features):
        raise HTTPException(
            status_code=400,
            detail=f"Enter exactly {len(uploaded_features)} feature values"
        )

    prediction = uploaded_model.predict([request.features])

    return {"prediction": str(prediction[0])}
