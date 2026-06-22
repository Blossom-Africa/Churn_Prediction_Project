import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'telco_churn.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_model.pkl')

TARGET_COL   = 'Churn'
TEST_SIZE    = 0.2
RANDOM_STATE = 42

DROP_COLS = ['customerID']

NUMERICAL_FEATURES = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']

BINARY_COLS = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']

CATEGORICAL_FEATURES = [
    'gender', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport',
    'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
]

MODEL_PARAMS = {
    'n_estimators':  200,
    'learning_rate': 0.05,
    'num_leaves':    31,
    'random_state':  RANDOM_STATE,
    'verbose':       -1
}
