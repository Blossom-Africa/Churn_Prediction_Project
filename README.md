# Telco Customer Churn Predictor

Predicts whether a telecom customer will churn based on account and service features.

## Dataset
Download from Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
Save as `data/telco_churn.csv`

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Mac/Linux
# venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

## Usage

```bash
# Train the model
python src/train.py

# Evaluate the model
python src/evaluate.py

# Launch the Streamlit app
streamlit run app.py
```

## Project Structure

```
classification_project/
├── data/             # place telco_churn.csv here
├── models/           # trained model saved here after training
├── src/
│   ├── config.py     # paths and parameters
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
└── app.py            # Streamlit application
```

## Group Assignments
- Group 1: src/preprocessing.py and src/train.py
- Group 2: src/evaluate.py, src/predict.py, and app.py
