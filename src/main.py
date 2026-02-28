# src/main.py
import sys
import os

import matplotlib
matplotlib.use("Agg")

from preprocessing import load_data, preprocess
from train import get_models
from evaluate import (
    plot_confusion_matrix,
    compute_metrics,
    plot_roc_pr_curves,
    evaluate_with_threshold,
    find_best_threshold,
)


def main():
    print("UPDATED VERSION IS RUNNING")

    # Load and preprocess
    df = load_data("creditcard.csv")
    X_train, X_test, y_train, y_test, features, scaler = preprocess(df)

    # Get model dict and train + evaluate each model
    models = get_models()

    for name, model in models.items():
        print(f"\n=== {name} ===")
        try:
            model.fit(X_train, y_train)
        except Exception as e:
            print(f"Failed to train {name}: {e}")
            continue

        metrics = compute_metrics(model, X_test, y_test)
        print(f"\n{name} metrics (Threshold=0.5):\n{metrics}")

        print("\nThreshold tuning:")
        for t in [0.3, 0.5, 0.7, 0.8, 0.9]:
            precision, recall, f1 = evaluate_with_threshold(model, X_test, y_test, t)
            print(f"Threshold {t} → Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

        best_t, best_f1 = find_best_threshold(model, X_test, y_test)
        print(f"\nBest threshold (max F1): {best_t:.2f} | F1: {best_f1:.3f}")

        try:
            plot_confusion_matrix(model, X_test, y_test, threshold=best_t, title=name)
        except Exception as e:
            print(f"Could not plot confusion matrix for {name}: {e}")

    # Plot ROC / PR curves for the trained models
    try:
        plot_roc_pr_curves(models, X_test, y_test)
    except Exception as e:
        print(f"Could not plot ROC/PR curves: {e}")


if __name__ == "__main__":
    main()