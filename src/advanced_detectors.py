
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def detect_with_isolation_forest(
    X_train,
    contamination="auto",
    random_state=42
):

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100
    )

    predictions = model.fit_predict(X_train)

    suspicious_indices = np.where(predictions == -1)[0]

    return suspicious_indices.tolist()


def detect_with_lof(
    X_train,
    contamination="auto",
    n_neighbors=5
):

    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination
    )

    predictions = model.fit_predict(X_train)

    suspicious_indices = np.where(predictions == -1)[0]

    return suspicious_indices.tolist()
