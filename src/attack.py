import numpy as np

def simulate_label_flipping(y_train, poison_rate=0.15, random_state=42):

    # Create an independent, writable NumPy array
    y_train_poisoned = np.array(
        y_train,
        copy=True
    ).reshape(-1)

    num_samples = len(y_train_poisoned)
    num_to_poison = int(num_samples * poison_rate)

    rng = np.random.default_rng(random_state)

    indices_to_flip = rng.choice(
        num_samples,
        size=num_to_poison,
        replace=False
    )

    valid_classes = np.unique(y_train_poisoned)

    for idx in indices_to_flip:

        original_label = y_train_poisoned[idx]

        possible_labels = valid_classes[
            valid_classes != original_label
        ]

        new_label = rng.choice(possible_labels)

        y_train_poisoned[idx] = new_label

    return y_train_poisoned


# ==========================================================
# NEW ENHANCEMENT: Feature Perturbation Attack
# ==========================================================
def simulate_feature_perturbation(X_train, poison_rate=0.15, random_state=42):
    """
    Simulates feature poisoning by adding extreme statistical noise 
    to a fraction of the training data. This gives Isolation Forest 
    and LOF a fair chance to detect anomalies.
    """
    X_poisoned = np.array(X_train, copy=True)
    num_samples = len(X_poisoned)
    num_to_poison = int(num_samples * poison_rate)
    
    rng = np.random.default_rng(random_state)
    indices_to_poison = rng.choice(num_samples, size=num_to_poison, replace=False)
    
    # Perturb features by multiplying by a random value between 5 and 10
    for idx in indices_to_poison:
        X_poisoned[idx] = X_poisoned[idx] * rng.uniform(5.0, 10.0)
        
    return X_poisoned, indices_to_poison.tolist()