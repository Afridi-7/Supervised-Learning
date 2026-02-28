# src/evaluate.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# Default Confusion Matrix (threshold = 0.5)
# --------------------------------------------------

def plot_confusion_matrix(model, X_test, y_test, threshold=0.5, title="Confusion Matrix"):
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{title} (Threshold={threshold})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# --------------------------------------------------
# Standard Metrics (threshold = 0.5)
# --------------------------------------------------

def compute_metrics(model, X_test, y_test, threshold=0.5):
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probs),
        "Avg-Precision": average_precision_score(y_test, probs)
    }

    return metrics


# --------------------------------------------------
# Threshold Evaluation
# --------------------------------------------------

def evaluate_with_threshold(model, X_test, y_test, threshold):
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    return precision, recall, f1


# --------------------------------------------------
# Automatically Find Best Threshold (maximize F1)
# --------------------------------------------------

def find_best_threshold(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]

    best_threshold = 0.5
    best_f1 = 0

    for t in np.arange(0.1, 0.99, 0.01):
        y_pred = (probs >= t).astype(int)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    return best_threshold, best_f1


# --------------------------------------------------
# ROC + Precision-Recall Curves
# --------------------------------------------------

def plot_roc_pr_curves(models, X_test, y_test):
    colors = plt.cm.tab10.colors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,5))

    for i, (name, model) in enumerate(models.items()):
        probs = model.predict_proba(X_test)[:,1]

        fpr, tpr, _ = roc_curve(y_test, probs)
        ax1.plot(fpr, tpr,
                 label=f"{name} (AUC={roc_auc_score(y_test, probs):.2f})",
                 color=colors[i % 10])

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax2.plot(rec, prec, label=name, color=colors[i % 10])

    ax1.plot([0,1],[0,1],"k--")
    ax1.set(title="ROC Curve", xlabel="FPR", ylabel="TPR")
    ax2.set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision")

    ax1.legend()
    ax2.legend()
    plt.show()