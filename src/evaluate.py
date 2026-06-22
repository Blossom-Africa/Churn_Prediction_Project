import pickle
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, average_precision_score
)

from src.preprocessing import load_data, prepare_features
from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE


def load_model(path=MODEL_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    print(f'ROC-AUC:           {roc_auc_score(y_test, y_prob):.4f}')
    print(f'Average Precision: {average_precision_score(y_test, y_prob):.4f}')
    return y_pred, y_prob


def plot_confusion_matrix(y_test, y_pred, save_path=None):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    return fig


def plot_roc_curve(y_test, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {auc:.4f}')
    ax.plot([0, 1], [0, 1], 'gray', linestyle='--', lw=1.2)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    df = load_data()
    X, y = prepare_features(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = load_model()
    y_pred, y_prob = evaluate_model(model, X_test, y_test)
    plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png')
    plot_roc_curve(y_test, y_prob, save_path='roc_curve.png')
    plt.show()
