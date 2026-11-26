import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

print("\n===== IMBALANCED DATASET =====")

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    n_classes=2,
    weights=[0.95, 0.05],
    random_state=42
)

print("Total Samples:", len(y))
print("Normal Transactions:", np.sum(y == 0))
print("Fraud Transactions:", np.sum(y == 1))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )
}

print("\n===== MODEL TRAINING =====")

probabilities = {}
results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    y_probability = model.predict_proba(X_test)[:, 1]

    probabilities[name] = y_probability

    y_prediction = (y_probability >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_probability)

    f1 = f1_score(
        y_test,
        y_prediction,
        zero_division=0
    )

    results.append({
        "Model": name,
        "AUC": auc,
        "F1": f1
    })

    print(name, "trained successfully")

print("\n===== ROC CURVE AND AUC =====")

plt.figure(figsize=(9, 6))

for name, y_probability in probabilities.items():

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    auc = roc_auc_score(y_test, y_probability)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.4f})"
    )

    print(name, "AUC:", round(auc, 4))


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.legend()
plt.grid(True)
plt.tight_layout()

os.makedirs("Task2_Images", exist_ok=True)

plt.savefig("Task2_Images/roc_curve.png")
plt.show()
plt.close()

print("\n===== THRESHOLD WITH AT LEAST 80% RECALL =====")

for name, y_probability in probabilities.items():

    best_threshold = None
    best_precision = -1
    best_recall = 0

    for threshold in np.linspace(0, 1, 1001):

        y_prediction = (
            y_probability >= threshold
        ).astype(int)

        precision = precision_score(
            y_test,
            y_prediction,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_prediction,
            zero_division=0
        )

        if recall >= 0.80 and precision > best_precision:

            best_precision = precision
            best_recall = recall
            best_threshold = threshold

    print("\nModel:", name)

    if best_threshold is not None:

        print("Selected Threshold:", round(best_threshold, 4))
        print("Precision:", round(best_precision, 4))
        print("Recall:", round(best_recall, 4))

    else:

        print("No threshold achieved at least 80% recall.")

print("\n===== PRECISION-RECALL CURVE =====")

plt.figure(figsize=(9, 6))

for name, y_probability in probabilities.items():

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_probability
    )

    plt.plot(
        recall,
        precision,
        label=name
    )

plt.title("Precision-Recall Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("Task2_Images/precision_recall_curve.png")
plt.show()
plt.close()

results_df = pd.DataFrame(results)

results_df["AUC"] = results_df["AUC"].round(4)
results_df["F1"] = results_df["F1"].round(4)

print(results_df.to_string(index=False))
print("1. Use F1 Score when you need to balance precision and recall.")
print("2. F1 is useful when false positives and false negatives matter.")
print("3. Use AUC to compare how well models separate two classes.")
print("4. AUC evaluates performance across different classification thresholds.")


