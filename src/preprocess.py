import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

# ── Load ──────────────────────────────────────────────────────────────────────
def load_data():
    data = fetch_openml('credit-g', version=1, as_frame=True)
    df = data.frame.copy()
    df['class'] = (df['class'] == 'good').astype(int)  # 1 = good, 0 = bad
    return df

# ── EDA ───────────────────────────────────────────────────────────────────────
def explore(df):
    print("Shape:", df.shape)
    print("\nClass distribution:\n", df['class'].value_counts())
    print("\nMissing values:\n", df.isnull().sum().sum())
    print("\nDtypes:\n", df.dtypes.value_counts())

# ── Preprocess ────────────────────────────────────────────────────────────────
def preprocess(df):
    df = df.copy()

    cat_cols = df.select_dtypes(include='category').columns.tolist()
    num_cols = df.select_dtypes(include='number').columns.tolist()
    num_cols = [c for c in num_cols if c != 'class']

    # Encode categoricals
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # Scale numericals
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    X = df.drop(columns=['class'])
    y = df['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save artifacts
    os.makedirs('outputs', exist_ok=True)
    pickle.dump(scaler, open('outputs/scaler.pkl', 'wb'))
    pickle.dump(le_dict, open('outputs/le_dict.pkl', 'wb'))

    return X_train, X_test, y_train, y_test, X.columns.tolist()

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_data()
    explore(df)
    X_train, X_test, y_train, y_test, features = preprocess(df)
    print("\nTrain size:", X_train.shape)
    print("Test size:", X_test.shape)
    print("Features:", features)