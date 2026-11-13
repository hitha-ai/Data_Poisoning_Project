import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import cross_val_predict

def detect_with_supervised_ai(X_train, y_train_poisoned, true_poisoned_indices, random_state=42):
    # 1. FORCE to numpy array to avoid Pandas indexing errors
    y_poisoned_array = np.asarray(y_train_poisoned).reshape(-1)
    
    # 2. KNN Consistency (excluding self)
    knn = NearestNeighbors(n_neighbors=6)
    knn.fit(X_train)
    distances, indices = knn.kneighbors(X_train)
    
    # We exclude index 0 (the sample itself) to prevent self-influence
    consistency_scores = []
    for i in range(len(X_train)):
        neighbor_labels = y_poisoned_array[indices[i][1:]]
        current_label = y_poisoned_array[i]
        # Score = fraction of neighbors that agree with the current label
        score = np.mean(neighbor_labels == current_label)
        consistency_scores.append(score)
        
    consistency_scores = np.array(consistency_scores)
    
    # 3. Build detector features
    X_detect = np.column_stack((X_train, consistency_scores))
    
    # 4. Create target labels (1 = poisoned, 0 = clean)
    y_detect = np.zeros(len(y_poisoned_array))
    y_detect[true_poisoned_indices] = 1
    
    # 5. Train and Predict using Cross-Validation (prevents overfitting/data leakage)
    detector = RandomForestClassifier(n_estimators=100, random_state=random_state, class_weight='balanced')
    
    # cross_val_predict ensures each sample is predicted by a model that DID NOT train on it
    predictions = cross_val_predict(detector, X_detect, y_detect, cv=5)
    
    suspicious_indices = np.where(predictions == 1)[0].tolist()
    
    return suspicious_indices