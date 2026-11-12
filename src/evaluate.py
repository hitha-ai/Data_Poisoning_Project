
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def train_and_evaluate(X_train, y_train, X_test, y_test):

    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)

    predictions = rf.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0
        )
    }

    return results
