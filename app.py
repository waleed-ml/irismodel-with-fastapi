
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model
model = joblib.load("iris.pkl")

# Create FastAPI instance
app = FastAPI(title="Iris Classifier API")

# Input schema
class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Routes
@app.get("/")
def home():
    return {"message": "Iris prediction API is running!"}

@app.post("/predict")
def predict(iris: IrisRequest):
    # Convert input to numpy array
    data = np.array([[iris.sepal_length, iris.sepal_width, iris.petal_length, iris.petal_width]])
    prediction = model.predict(data)[0]

    # Class names from sklearn iris dataset
    classes = ["setosa", "versicolor", "virginica"]
    return {
        "prediction": int(prediction),
        "class_name": classes[prediction]
    }