import pickle
import pandas as pd
from src.preprocessing import clean_data, encode_features
from src.config import MODEL_PATH, TARGET_COL


def load_model(path=MODEL_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)


def get_feature_order(model):
    """
    Get the exact column order the model expects.
    Works for XGBoost, LightGBM, sklearn models, and Pipelines.
    """
    # Direct sklearn / XGBoost / LightGBM
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    # XGBoost booster
    if hasattr(model, 'get_booster'):
        names = model.get_booster().feature_names
        if names:
            return names
    # Pipeline — check the final estimator
    if hasattr(model, 'named_steps'):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, 'feature_names_in_'):
                return list(step.feature_names_in_)
    return None


def align_columns(df, model):
    """
    Reorder DataFrame columns to match the exact order
    the model was trained on. Fixes feature_names mismatch errors.
    """
    feature_order = get_feature_order(model)
    if feature_order is not None:
        # Keep only columns the model knows about, in the right order
        cols = [c for c in feature_order if c in df.columns]
        df = df[cols]
    return df


def predict_single(model, input_dict):
    df = pd.DataFrame([input_dict])
    df = clean_data(df)
    df = encode_features(df)
    df = df.drop(columns=[TARGET_COL], errors='ignore')
    df = align_columns(df, model)

    prediction  = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {
        'prediction':  prediction,
        'label':       'Churn' if prediction == 1 else 'No Churn',
        'probability': round(probability, 4)
    }


def predict_batch(model, df):
    df_proc = clean_data(df.copy())
    df_proc = encode_features(df_proc)
    df_proc = df_proc.drop(columns=[TARGET_COL], errors='ignore')
    df_proc = align_columns(df_proc, model)

    predictions   = model.predict(df_proc)
    probabilities = model.predict_proba(df_proc)[:, 1]

    result = df.copy()
    result['Prediction']        = predictions
    result['Churn_Probability'] = probabilities.round(4)
    result['Label']             = result['Prediction'].map({1: 'Churn', 0: 'No Churn'})
    return result