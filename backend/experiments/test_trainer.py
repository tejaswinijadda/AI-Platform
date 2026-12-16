from sklearn.datasets import load_iris
from backend.services.model_trainer import ModelTrainer
iris = load_iris()

X = iris.data
y = iris.target

trainer = ModelTrainer()

result = trainer.train(X, y)

print("AI Platform Model Trainer Test")
print("Training Samples:", result["training_samples"])
print("Testing Samples:", result["testing_samples"])
print("Accuracy:", result["accuracy"] * 100, "%")

prediction = trainer.predict([[5.1, 3.5, 1.4, 0.2]])

print("Predicted Flower:", iris.target_names[prediction[0]])