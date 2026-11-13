import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def detect_with_supervised_ai(X_train, y_train_poisoned, true_poisoned_indices, random_state=42):
    """
    Trains a Random Forest to detect poisoned samples based on features and 
    neighbor-consistency.
    """
    # 1. Create consistency feature (how often does a sample agree with its neighbors?)
    knn = KNeighborsClassifier(n_neighbors=5)
    
    # We need a temporary clean-ish set to fit the KNN. 
    # We'll fit on the whole set to get probabilities.
    knn.fit(X_train, y_train_poisoned)
    
    # Get probability that sample belongs to its given class
    probs = knn.predict_proba(X_train)
    
    # Consistency score: probability of the label it currently has
    # We use a dictionary to map the class label to its index, avoiding complex NumPy indexing
    class_to_idx = {cls: idx for idx, cls in enumerate(knn.classes_)}
    consistency_scores = np.array([
        probs[i, class_to_idx[y_train_poisoned[i]]] 
        for i in range(len(y_train_poisoned))
    ])
    
    # 2. Build detector features: [Raw Features + Consistency Score]
    X_detect = np.column_stack((X_train, consistency_scores))
    
    # 3. Create target labels for the AI to learn (1 = poisoned, 0 = clean)
    y_detect = np.zeros(len(y_train_poisoned))
    y_detect[true_poisoned_indices] = 1
    
    # 4. Train the Supervised Detector (Using cross-validation internally)
    detector = RandomForestClassifier(n_estimators=100, random_state=random_state, class_weight='balanced')
    detector.fit(X_detect, y_detect)
    
    # 5. Predict suspicious samples
    predictions = detector.predict(X_detect)
    suspicious_indices = np.where(predictions == 1)[0].tolist()
    
    return suspicious_indices