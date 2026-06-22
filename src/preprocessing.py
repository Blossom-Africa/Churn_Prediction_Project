import pandas as pd
from sklearn.preprocessing import LabelEncoder
from src.config import (
    DATA_PATH, TARGET_COL, DROP_COLS,
    NUMERICAL_FEATURES, BINARY_COLS, CATEGORICAL_FEATURES
)


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    df = df.drop(columns=DROP_COLS, errors='ignore')
    # TotalCharges can contain whitespace strings
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    return df


def encode_features(df):
    df = df.copy()
    # Gender
    if 'gender' in df.columns:
        df['gender'] = (df['gender'] == 'Male').astype(int)
    # Binary Yes/No columns
    binary_map = {'Yes': 1, 'No': 0}
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map(binary_map).fillna(0).astype(int)
    # Multi-category columns
    le = LabelEncoder()
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and col != 'gender':
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def prepare_features(df):
    df = clean_data(df)
    # Encode target
    if TARGET_COL in df.columns:
        df[TARGET_COL] = (df[TARGET_COL] == 'Yes').astype(int)
    df = encode_features(df)
    X = df.drop(columns=[TARGET_COL], errors='ignore')
    y = df[TARGET_COL] if TARGET_COL in df.columns else None
    return X, y
