import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(filepath, test_size=0.2, random_state=42):
    df = pd.read_csv(filepath)
    X = df.drop('Type', axis=1)
    y = df['Type']
    
    # Split FIRST to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Impute missing values using ONLY the training mean
    train_mean = X_train.mean()
    X_train = X_train.fillna(train_mean)
    X_test = X_test.fillna(train_mean)
    
    # Scale using ONLY the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test