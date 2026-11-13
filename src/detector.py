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
    
    # FORCE to numpy array to avoid Pandas indexing errors
    y_poisoned_array = np.asarray(y_train_poisoned).reshape(-1)
    y_train_corrected = y_poisoned_array.copy()

    for i in range(len(X_train)):
        # Exclude the sample itself by ensuring we don't pick index i
        neighbor_indices = [j for j in indices[i] if j != i][:k_neighbors]
        
        # Use the NumPy array for indexing
        neighbor_labels = y_poisoned_array[neighbor_indices]
        current_label = y_poisoned_array[i]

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