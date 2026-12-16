
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("AI Model Training Completed!")
print("Total Training Samples:", len(X_train))
print("Total Testing Samples:", len(X_test))
print("Model Accuracy:", accuracy * 100, "%")

sample = [[5.1, 3.5, 1.4, 0.2]]

result = model.predict(sample)

print("Predicted Flower:", iris.target_names[result[0]])
