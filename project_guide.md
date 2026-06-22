# Project Guide — Classification and Regression

---

## Why We Split the Code Into Separate Files

When you work in a notebook, everything is in one place. That works for learning and exploration. It does not work when you are building something real.

Here is why the files are split the way they are:

**config.py** holds every path, column name, and parameter in one place. If the dataset moves or you want to change a model parameter, you change it once here and every other file picks it up. You never have to hunt through five files to find where a path is hardcoded.

**preprocessing.py** handles everything to do with the data — loading, cleaning, encoding. It knows nothing about models. This matters because if you change your model later, you do not touch the preprocessing. They are independent.

**train.py** trains the model. It imports from preprocessing and config but does not know anything about the app. Its only job is to produce a saved model file.

**evaluate.py** measures how good the model is. Again, it does not know about the app. You can run it any time to check performance without touching anything else.

**predict.py** takes the saved model and makes predictions. This is what the app calls. It does not know how the model was trained — it just loads it and uses it.

**app.py** is the interface. It calls predict.py. It never touches training or evaluation.

The rule is simple: each file has one job and talks only to the files it needs. This is called separation of concerns. When something breaks, you know exactly which file to look at.

---

## The Steps in a Machine Learning Project

This is the sequence every ML project follows regardless of the algorithm or dataset.

```
1. Define the problem
   What are we predicting? What does success look like?

2. Load and explore the data
   What does it look like? What are the features? Is anything missing?

3. Preprocess
   Clean the data, handle missing values, encode categoricals, engineer features

4. Split
   Separate into training set and test set
   The test set is locked away — the model never sees it during training

5. Train and tune
   Train multiple models with RandomizedSearchCV
   Cross-validation finds the best hyperparameters without touching the test set

6. Evaluate
   Run the best model on the test set
   Measure performance with the right metrics for the problem

7. Deploy
   Save the model, build an interface, push to the cloud
```

Every file in this project maps to one of these steps.

---

## How to Run the Classification Project

The classification project predicts customer churn using the Telco dataset.

```bash
# Navigate to the project folder
cd classification_teaching

# Activate your environment
source venv/bin/activate          # Mac / Linux
venv\Scripts\activate.bat         # Windows
conda activate classification_env # Anaconda

# Train all models and compare them
python -m src.train

# Evaluate the best model on the test set
python -m src.evaluate

# Launch the Streamlit app
streamlit run app.py
```

When you run `python -m src.train` it will:
- Train Decision Tree, Random Forest, XGBoost, LightGBM, and SVM
- Tune each one with RandomizedSearchCV (20 iterations, 5-fold CV)
- Print a comparison table showing ROC-AUC, Precision, Recall, and F1 for each
- Automatically save the best model to `models/best_model.pkl`

This takes a few minutes because it is running cross-validation for five models.

---

## How to Run the Regression Project

The regression project predicts house sale prices using the House Sales dataset.

```bash
# Navigate to the project folder
cd regression_teaching

# Activate your environment
source venv/bin/activate
venv\Scripts\activate.bat
conda activate regression_env

# Train all models and compare them
python -m src.train

# Evaluate the best model
python -m src.evaluate

# Launch the Streamlit app
streamlit run app.py
```

When you run `python -m src.train` it will do the same thing — train five models, tune each one, print a comparison table showing R², MAE, and RMSE, and save the best model.

---

## The Imbalance Question — Do We Balance or Not?

### The credit scoring dataset

The credit scoring dataset has 67,396 non-defaulters and 1,258 defaulters. That is a 98:2 ratio.

The question is: do we apply balancing techniques like SMOTE or do we leave the data as it is?

**In this case — we do not balance. Here is why.**

The imbalance in the data reflects reality. In real life, most borrowers repay their loans. Defaults are rare. The data is just showing us how the world actually looks.

If we use SMOTE to create synthetic defaulters and make the classes 50:50, we are telling the model that defaults are just as common as repayments. That is not true. We are feeding the model a distorted picture of the world.

Instead, we do two things:

**1. Use scale_pos_weight in XGBoost and LightGBM**

This tells the model: a mistake on a defaulter costs more than a mistake on a non-defaulter. It does not change the data — it changes how the model weighs its errors during training. The model still sees the real distribution but it pays more attention to the rare class.

**2. Use the right evaluation metrics**

Accuracy is useless here. A model that predicts "no default" for everyone gets 98% accuracy and catches zero defaulters. We use Recall, Precision, F1, and ROC-AUC because they specifically measure how well the model finds the rare class.

---

## When to Balance and When Not To

This is a decision that depends on the problem, not a rule you always follow.

**Use balancing techniques when:**

- The minority class is extremely rare (less than 1-2%) and the model completely ignores it even with class weighting
- You have a small dataset and the model cannot learn the minority class from so few examples
- The cost of missing the minority class is so high that you need to be aggressive (fraud detection, disease diagnosis)
- Your model does not support class weighting natively — MLPClassifier in sklearn is one example

**Do not use balancing when:**

- The imbalance reflects real life and you want the model to understand the real distribution
- Your model supports class weighting or scale_pos_weight natively — use that instead
- The dataset is large enough that the model has enough minority class examples to learn from
- You can handle the imbalance through threshold adjustment after training

**The general principle:**

Try class weighting first. It is the least invasive approach — it adjusts how the model learns without touching the data. If the results are still poor on the minority class, try SMOTE. Always evaluate on the original imbalanced test set regardless of what you did during training.

---

## The Right Metrics for Each Problem

### Classification — Credit Default

| Metric | Use it for |
|---|---|
| Recall | Most important — how many defaulters did we catch? |
| Precision | How many flagged people truly defaulted? |
| F1 | Balance of both when you cannot sacrifice either |
| ROC-AUC | Comparing models against each other |
| Accuracy | Do not use — misleading on imbalanced data |

### Regression — House Prices

| Metric | Use it for |
|---|---|
| MAE | Average prediction error in the same unit as the target (dollars) |
| RMSE | Penalises large errors more — useful when big mistakes are costly |
| R² | How much of the variance in price does the model explain? |

---

## One Thing to Remember

The choice of evaluation metric is a business decision disguised as a technical one.

A bank cares more about catching defaulters than about overall accuracy. That drives the choice of Recall as the primary metric. A real estate company cares about how close the predicted price is to the actual price. That drives the choice of MAE or RMSE.

Before you train any model, ask: what does success look like for the person using this? The answer tells you which metric to optimise for.
