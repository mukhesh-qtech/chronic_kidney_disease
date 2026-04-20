import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def load_and_preprocess():

    # Base directory path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Dataset paths
    train_path = os.path.join(base_dir, "data", "uci_ckd.csv")
    test_path = os.path.join(base_dir, "data", "ckd-dataset-v2.csv")

    # Load datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Convert column names to lowercase
    train_df.columns = train_df.columns.str.lower()
    test_df.columns = test_df.columns.str.lower()

    # Rename Dataset B columns to match Dataset A
    if 'bp (diastolic)' in test_df.columns:
        test_df.rename(columns={'bp (diastolic)': 'bp'}, inplace=True)

    if 'class' in test_df.columns:
        test_df.rename(columns={'class': 'classification'}, inplace=True)

    # Common clinical features
    features = ['age','bp','bgr','bu','sc','sod','pot','hemo']

    # Select required columns
    train_df = train_df[features + ['classification']]
    test_df = test_df[features + ['classification']]

    # Replace '?' with NaN
    train_df.replace('?', np.nan, inplace=True)
    test_df.replace('?', np.nan, inplace=True)

    # Convert feature columns to numeric
    for col in features:
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

    # Fill missing feature values
    # Fill missing in TRAIN using its own mean
    train_means = train_df[features].mean()

    train_df[features] = train_df[features].fillna(train_means)

    # Fill TEST using TRAIN means (no leakage)
    test_df[features] = test_df[features].fillna(train_means)


    # Clean label column
    train_df['classification'] = train_df['classification'].astype(str).str.strip()
    test_df['classification'] = test_df['classification'].astype(str).str.strip()

    # Map labels
    train_df['classification'] = train_df['classification'].map({'ckd':1,'notckd':0})
    test_df['classification'] = test_df['classification'].map({'ckd':1,'notckd':0})

    # Drop rows where label is NaN
    train_df = train_df.dropna(subset=['classification'])
    test_df = test_df.dropna(subset=['classification'])

    # Separate X and y
    X_train = train_df[features]
    y_train = train_df['classification']

    X_test = test_df[features]
    y_test = test_df['classification']

    # Normalize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # PCA to 4 features (for 4 qubits)
    pca = PCA(n_components=6)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    return X_train, X_test, y_train, y_test
