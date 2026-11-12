import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(filepath, test_size=0.2, random_state=42):
    """
    Loads the Glass dataset, handles missing values, and scales features.
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # The Glass dataset sometimes has missing values; fill with column mean
    df = df.fillna(df.mean())
    
    # Separate features (X) and target label (y)
    # Assuming the target column is named 'Type' (standard for Glass dataset)
    X = df.drop('Type', axis=1)
    y = df['Type']
    
    # Split into train and test sets
    # We keep the test set CLEAN to evaluate how the model performs on good data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale the features (Mean = 0, Variance = 1)
    # We fit on train and transform both to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test