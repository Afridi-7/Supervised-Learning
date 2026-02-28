# src/preprocessing.py
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42

def load_data(filepath="creditcard.csv"):
    """Load dataset or generate synthetic data if not found."""
    if os.path.exists(filepath):
        print(f"Loading real dataset from '{filepath}' …")
        df = pd.read_csv(filepath)
    else:
        print("File not found, generating synthetic data …")
        df = _generate_synthetic_data()
    return df

def _generate_synthetic_data(n_legit=5000, n_fraud=250):
    rng = np.random.default_rng(RANDOM_STATE)
    def make_block(n, fraud=False):
        v_cols = {f"V{i}": rng.normal(1.5 if fraud else 0, 1, n) for i in range(1, 29)}
        df = pd.DataFrame(v_cols)
        df["Time"] = rng.uniform(0, 172_792, n)
        df["Amount"] = rng.exponential(50 if fraud else 88, n).clip(0.01, 5000)
        df["Class"] = int(fraud)
        return df
    return pd.concat([make_block(n_legit), make_block(n_fraud, fraud=True)],
                     ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)

def preprocess(df):
    """Log-transform Amount, drop Time & Amount, scale features, split, and SMOTE."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])
    df.drop(columns=["Time", "Amount"], inplace=True)
    X = df.drop(columns=["Class"])
    y = df["Class"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)

    return X_train_res, X_test_sc, y_train_res, y_test, feature_names, scaler