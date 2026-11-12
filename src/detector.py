
from sklearn.neighbors import NearestNeighbors
import numpy as np


def detect_poisoned_samples(
    X_train,
    y_train_poisoned,
    k_neighbors=5,
    min_agreement=4
):

    knn = NearestNeighbors(n_neighbors=k_neighbors + 1)
    knn.fit(X_train)

    distances, indices = knn.kneighbors(X_train)

    suspicious_indices = []
    y_train_corrected = np.array(
        y_train_poisoned, copy=True
    ).reshape(-1)

    for i in range(len(X_train)):

        # Exclude the sample itself
        neighbor_indices = indices[i][1:]

        neighbor_labels = y_train_poisoned[neighbor_indices]

        current_label = y_train_poisoned[i]

        labels, counts = np.unique(
            neighbor_labels,
            return_counts=True
        )

        majority_position = np.argmax(counts)

        majority_label = labels[majority_position]
        majority_votes = counts[majority_position]

        # Flag only when a strong alternative majority exists
        if (
            majority_label != current_label
            and majority_votes >= min_agreement
        ):

            suspicious_indices.append(i)

            # Correct the suspicious label
            y_train_corrected[i] = majority_label

    return suspicious_indices, y_train_corrected
