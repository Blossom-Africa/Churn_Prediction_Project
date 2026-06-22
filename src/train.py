import pickle
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from xgboost import XGBClassifier
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')
from scipy.stats import randint, loguniform, uniform

from src.preprocessing import load_data, prepare_features
from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE


def get_models_and_params(spw):
    """
    Define all models and their hyperparameter search spaces.
    spw = scale_pos_weight (handles class imbalance for boosting models)
    """
    models = {
        'Decision Tree': (
            DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE),
            {
                'max_depth':         randint(3, 15),
                'min_samples_split': randint(2, 50),
                'min_samples_leaf':  randint(1, 20),
                'criterion':         ['gini', 'entropy']
            }
        ),
        'Random Forest': (
            RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
            {
                'n_estimators':    randint(100, 400),
                'max_depth':       randint(3, 15),
                'max_features':    ['sqrt', 'log2'],
                'min_samples_leaf':randint(1, 20)
            }
        ),
        'XGBoost': (
            XGBClassifier(scale_pos_weight=spw, eval_metric='logloss',
                          verbosity=0, random_state=RANDOM_STATE),
            {
                'n_estimators':   randint(100, 400),
                'learning_rate':  loguniform(1e-3, 3e-1),
                'max_depth':      randint(2, 8),
                'subsample':      uniform(0.6, 0.4),
                'colsample_bytree':uniform(0.5, 0.5)
            }
        ),
        'LightGBM': (
            lgb.LGBMClassifier(scale_pos_weight=spw, random_state=RANDOM_STATE, verbose=-1),
            {
                'n_estimators':  randint(100, 400),
                'learning_rate': loguniform(1e-3, 3e-1),
                'num_leaves':    randint(20, 100),
                'max_depth':     randint(3, 10),
                'subsample':     uniform(0.6, 0.4)
            }
        ),
        'SVM': (
            Pipeline([
                ('scaler', StandardScaler()),
                ('svm', SVC(class_weight='balanced', probability=True,
                            random_state=RANDOM_STATE))
            ]),
            {
                'svm__C':      loguniform(1e-2, 1e2),
                'svm__kernel': ['rbf', 'linear'],
                'svm__gamma':  ['scale', 'auto']
            }
        )
    }
    return models


def tune_and_compare(models, X_train, y_train, X_test, y_test, n_iter=20, cv=5):
    """
    Run RandomizedSearchCV for each model, evaluate on test set,
    and return a comparison DataFrame and the best model.
    """
    results = []
    best_models = {}

    for name, (model, params) in models.items():
        print(f'Tuning {name}...')
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=n_iter,
            cv=cv,
            scoring='roc_auc',
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        best_models[name] = best_model

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, labels=[1], zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)

        results.append({
            'Model':             name,
            'CV ROC-AUC':        round(search.best_score_, 4),
            'Test ROC-AUC':      round(roc_auc, 4),
            'Precision (Churn)': round(p[0], 4),
            'Recall (Churn)':    round(r[0], 4),
            'F1 (Churn)':        round(f[0], 4),
            'Best Params':       search.best_params_
        })
        print(f'  {name} — Test ROC-AUC: {roc_auc:.4f}  |  Recall: {r[0]:.4f}')

    results_df = pd.DataFrame(results).sort_values('Test ROC-AUC', ascending=False)
    return results_df, best_models


def save_model(model, path=MODEL_PATH):
    """Save the best model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f'Model saved: {path}')


if __name__ == '__main__':
    # Load and prepare data
    df = load_data()
    print(f'Data loaded: {df.shape}')

    X, y = prepare_features(df)
    print(f'Class distribution: {dict(y.value_counts())}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')

    # Compute scale_pos_weight for boosting models
    spw = int((y_train == 0).sum()) / int((y_train == 1).sum())
    print(f'scale_pos_weight: {spw:.2f}')

    # Get all models with their hyperparameter spaces
    models = get_models_and_params(spw)

    # Tune and compare all models
    print('\nRunning RandomizedSearchCV for all models (n_iter=20, cv=5)...\n')
    results_df, best_models = tune_and_compare(
        models, X_train, y_train, X_test, y_test, n_iter=20, cv=5
    )

    # Print comparison table
    print('\n--- Model Comparison ---')
    print(results_df[['Model', 'CV ROC-AUC', 'Test ROC-AUC',
                       'Precision (Churn)', 'Recall (Churn)', 'F1 (Churn)']].to_string(index=False))

    # Select best model by Test ROC-AUC
    best_model_name = results_df.iloc[0]['Model']
    best_model      = best_models[best_model_name]
    print(f'\nBest model: {best_model_name}')
    print(f'Test ROC-AUC: {results_df.iloc[0]["Test ROC-AUC"]}')

    # Save best model
    save_model(best_model)
    print('Training complete.')
