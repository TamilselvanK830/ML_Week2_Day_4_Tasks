import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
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

unique, counts = np.unique(y, return_counts=True)

print("Total Samples:", len(y))
print("Normal Transactions (0):", counts[0])
print("Fraud Transactions (1):", counts[1])

plt.figure(figsize=(6, 4))
plt.bar(["Normal", "Fraud"], counts)
plt.title("Imbalanced Dataset Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.show()
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\n===== MAJORITY CLASS MODEL =====")

majority_model = DummyClassifier(strategy="most_frequent")

majority_model.fit(X_train, y_train)

majority_predictions = majority_model.predict(X_test)

majority_accuracy = accuracy_score(y_test, majority_predictions)
majority_precision = precision_score(
    y_test, majority_predictions, zero_division=0
)
majority_recall = recall_score(
    y_test, majority_predictions, zero_division=0
)
majority_f1 = f1_score(
    y_test, majority_predictions, zero_division=0
)

print("Accuracy :", round(majority_accuracy, 4))
print("Precision:", round(majority_precision, 4))
print("Recall   :", round(majority_recall, 4))
print("F1 Score :", round(majority_f1, 4))
print("\n===== LOGISTIC REGRESSION MODEL =====")

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

print("\nClassification Report:")

print(classification_report(
    y_test,
    logistic_predictions,
    target_names=["Normal Transaction", "Fraud Transaction"],
    zero_division=0
))
print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_test,
    logistic_predictions,
    labels=[0, 1]
)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraud"]
)

disp.plot(cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.show()
tn, fp, fn, tp = cm.ravel()

print("\n===== CONFUSION MATRIX EXPLANATION =====")

print("True Positive (TP):", tp)
print("Fraud correctly predicted as Fraud")

print("\nTrue Negative (TN):", tn)
print("Normal correctly predicted as Normal")

print("\nFalse Positive (FP):", fp)
print("Normal incorrectly predicted as Fraud")

print("\nFalse Negative (FN):", fn)
print("Fraud incorrectly predicted as Normal")

print("\n===== BALANCED LOGISTIC REGRESSION =====")

balanced_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

balanced_model.fit(X_train, y_train)

balanced_predictions = balanced_model.predict(X_test)

print("\nBalanced Classification Report:")

print(classification_report(
    y_test,
    balanced_predictions,
    target_names=["Normal Transaction", "Fraud Transaction"],
    zero_division=0
))

print("\n===== MODEL PERFORMANCE COMPARISON =====")

results = pd.DataFrame({
    "Metrics": ["Accuracy", "Precision", "Recall", "F1 Score"],

    "Normal Logistic Regression": [
        accuracy_score(y_test, logistic_predictions),
        precision_score(y_test, logistic_predictions, zero_division=0),
        recall_score(y_test, logistic_predictions, zero_division=0),
        f1_score(y_test, logistic_predictions, zero_division=0)
    ],

    "Balanced Logistic Regression": [
        accuracy_score(y_test, balanced_predictions),
        precision_score(y_test, balanced_predictions, zero_division=0),
        recall_score(y_test, balanced_predictions, zero_division=0),
        f1_score(y_test, balanced_predictions, zero_division=0)
    ]
})

print(results.to_string(index=False))

print("\n===== BALANCED MODEL CONFUSION MATRIX =====")

balanced_cm = confusion_matrix(
    y_test,
    balanced_predictions,
    labels=[0, 1]
)

print(balanced_cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=balanced_cm,
    display_labels=["Normal", "Fraud"]
)

os.makedirs("Task1_Images", exist_ok=True)
plt.figure(figsize=(7, 5))
plt.bar(["Normal", "Fraud"], counts)
plt.title("Imbalanced Dataset Distribution")
plt.ylabel("Number of Transactions")
plt.savefig("Task1_Images/dataset_distribution.png")
plt.close()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Accuracy", "Precision", "Recall", "F1 Score"],
    [majority_accuracy, majority_precision, majority_recall, majority_f1]
)
plt.title("Majority Class Model Metrics")
plt.ylim(0, 1)
plt.savefig("Task1_Images/majority_model_metrics.png")
plt.close()

disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Fraud"])
disp.plot(cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.savefig("Task1_Images/logistic_confusion_matrix.png")
plt.close()

disp = ConfusionMatrixDisplay(
    balanced_cm,
    display_labels=["Normal", "Fraud"]
)
disp.plot(cmap="Greens")
plt.title("Balanced Logistic Regression Confusion Matrix")
plt.savefig("Task1_Images/balanced_confusion_matrix.png")
plt.close()

results.set_index("Metrics").plot(kind="bar", figsize=(8, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("Task1_Images/model_comparison.png")
plt.close()

disp.plot(cmap="Greens")
plt.title("Balanced Logistic Regression Confusion Matrix")
plt.show()
normal_recall = recall_score(
    y_test, logistic_predictions, zero_division=0
)

balanced_recall = recall_score(
    y_test, balanced_predictions, zero_division=0
)

normal_f1 = f1_score(
    y_test, logistic_predictions, zero_division=0
)

balanced_f1 = f1_score(
    y_test, balanced_predictions, zero_division=0
)

print("\n===== FINAL CONCLUSION =====")

print("1. The dataset contains more normal transactions than fraud transactions.")

print("2. The majority class model can achieve high accuracy but has zero fraud recall.")

print("3. Logistic Regression attempts to identify fraud transactions.")

print("4. class_weight='balanced' gives more importance to the minority class.")

print("5. Normal Model Recall:", round(normal_recall, 4))
print("6. Balanced Model Recall:", round(balanced_recall, 4))

print("7. Normal Model F1 Score:", round(normal_f1, 4))
print("8. Balanced Model F1 Score:", round(balanced_f1, 4))

if balanced_recall > normal_recall:
    print("\nBalanced model detects more fraud transactions.")
else:
    print("\nBalanced model did not improve fraud recall on this test set.")

