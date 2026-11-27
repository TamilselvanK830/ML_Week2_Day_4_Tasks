import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from scipy.stats import randint

X, y = make_classification(
    n_samples=2000,
    n_features=15,
    n_informative=8,
    n_redundant=3,
    n_classes=2,
    weights=[0.90, 0.10],
    random_state=42
)

print("Total Samples:", len(X))
print("Total Features:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

grid_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=grid_params,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

grid_search.fit(X_train, y_train)

grid_time = time.time() - start_time

print("\nGrid Search Best Parameters:")
print(grid_search.best_params_)

print("\nGrid Search Best F1 Score:")
print(round(grid_search.best_score_, 4))

print("\nGrid Search Time:")
print(round(grid_time, 2), "seconds")

random_params = {
    "n_estimators": randint(100, 601),
    "max_depth": [5, 10, 15, 20, 30, None],
    "min_samples_leaf": randint(1, 11)
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=random_params,
    n_iter=20,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    random_state=42,
    verbose=1
)

start_time = time.time()

random_search.fit(X_train, y_train)

random_time = time.time() - start_time

print("\nRandomized Search Best Parameters:")
print(random_search.best_params_)

print("\nRandomized Search Best F1 Score:")
print(round(random_search.best_score_, 4))

print("\nRandomized Search Time:")
print(round(random_time, 2), "seconds")

comparison = pd.DataFrame({
    "Search Method": ["Grid Search", "Randomized Search"],
    "Best F1 Score": [
        grid_search.best_score_,
        random_search.best_score_
    ],
    "Time (Seconds)": [
        grid_time,
        random_time
    ]
})

print(comparison.round(4).to_string(index=False))

grid_results = pd.DataFrame(grid_search.cv_results_)

grid_results = grid_results[
    [
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]
]

grid_results = grid_results.sort_values("rank_test_score")

print(grid_results.head(10).to_string(index=False))

random_results = pd.DataFrame(random_search.cv_results_)

random_results = random_results[
    [
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]
]

random_results = random_results.sort_values("rank_test_score")

print(random_results.head(10).to_string(index=False))

best_model = grid_search.best_estimator_

cv_scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

print("CV Scores:", np.round(cv_scores, 4))
print("Average CV F1:", round(cv_scores.mean(), 4))
y_pred = best_model.predict(X_test)

print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1 Score :", round(f1_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("1. The test set must remain unseen during model tuning.")
print("2. Tuning on test data causes data leakage and overfitting.")
print("3. The test set should evaluate final model performance only.")