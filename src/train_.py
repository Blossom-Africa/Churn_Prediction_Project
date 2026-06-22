import pickle
import os
from sklearn.model_selection import train_test_split
import lightgbm as lgb

from src.preprocessing import load_data, prepare_features
from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE, MODEL_PARAMS


def train_model(X_train, y_train):
    spw = int((y_train == 0).sum()) / int((y_train == 1).sum())
    params = MODEL_PARAMS.copy()
    params['scale_pos_weight'] = spw
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    print(f'Model trained. Classes: {dict(y_train.value_counts())}')
    return model


def save_model(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f'Model saved: {path}')


if __name__ == '__main__':
    df = load_data()
    print(f'Data loaded: {df.shape}')

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')

    model = train_model(X_train, y_train)
    save_model(model)
