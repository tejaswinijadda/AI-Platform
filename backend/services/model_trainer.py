
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


class ModelTrainer:

    def __init__(self):
        self.model = None
        self.accuracy = None

    def train(self, X, y):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = DecisionTreeClassifier(random_state=42)

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        self.accuracy = accuracy_score(y_test, predictions)

        return {
            "accuracy": self.accuracy,
            "training_samples": len(X_train),
            "testing_samples": len(X_test)
        }

    def predict(self, data):

        if self.model is None:
            raise ValueError("Train the model before prediction.")

        return self.model.predict(data)
