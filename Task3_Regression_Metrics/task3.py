import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("Task3_Images", exist_ok=True)

print("\n===== CALIFORNIA HOUSING DATASET =====")

housing = fetch_california_housing()

X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name="Price")

print("Total Rows:", len(X))
print("Total Features:", X.shape[1])

print("\nDataset Preview:")
print(X.head().to_string(index=False))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n===== DATASET SPLIT =====")
print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)
print("\n===== MEAN BASELINE MODEL =====")

baseline_predictions = np.full(
    len(y_test),
    y_train.mean()
)

print("Baseline Prediction:", round(y_train.mean(), 4))


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


linear_mae, linear_rmse, linear_r2 = calculate_metrics(
    y_test, linear_predictions
)

rf_mae, rf_rmse, rf_r2 = calculate_metrics(
    y_test, rf_predictions
)

baseline_mae, baseline_rmse, baseline_r2 = calculate_metrics(
    y_test, baseline_predictions
)

print("\n===== MODEL PERFORMANCE COMPARISON =====")

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest Regressor",
        "Mean Baseline"
    ],

    "MAE": [
        linear_mae,
        rf_mae,
        baseline_mae
    ],

    "RMSE": [
        linear_rmse,
        rf_rmse,
        baseline_rmse
    ],

    "R2": [
        linear_r2,
        rf_r2,
        baseline_r2
    ]
})

print(results.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

models_predictions = [
    ("Linear Regression", linear_predictions),
    ("Random Forest", rf_predictions),
    ("Mean Baseline", baseline_predictions)
]

for ax, (name, predictions) in zip(axes, models_predictions):

    ax.scatter(
        y_test,
        predictions,
        alpha=0.3
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_title(name)
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")

plt.suptitle("Predicted vs Actual Values")
plt.tight_layout()

plt.savefig("Task3_Images/predicted_vs_actual.png")
plt.show()
plt.close()
linear_residuals = y_test - linear_predictions

rf_residuals = y_test - rf_predictions

baseline_residuals = y_test - baseline_predictions

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

residual_data = [
    ("Linear Regression", linear_predictions, linear_residuals),
    ("Random Forest", rf_predictions, rf_residuals),
    ("Mean Baseline", baseline_predictions, baseline_residuals)
]

for ax, (name, predictions, residuals) in zip(axes, residual_data):

    ax.scatter(
        predictions,
        residuals,
        alpha=0.3
    )

    ax.axhline(y=0, linestyle="--")

    ax.set_title(name)
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")

plt.suptitle("Residual Analysis")
plt.tight_layout()

plt.savefig("Task3_Images/residual_analysis.png")
plt.show()
plt.close()

print("1. MAE measures the average absolute difference between actual and predicted values.")
print("2. RMSE gives more importance to large prediction errors than MAE.")
print("3. R-squared measures how much variation in the target is explained by the model.")
print("4. R-squared of 0.6 means the model explains 60% of the target variation.")

best_model = results.loc[results["RMSE"].idxmin(), "Model"]

print("Best model based on lowest RMSE:", best_model)

print("\nLower MAE and RMSE indicate smaller prediction errors.")
print("Higher R-squared generally indicates a better model fit.")
print("The mean baseline provides a reference for model performance.")
print("1. MAE measures the average absolute prediction error.")
print("2. RMSE penalizes large errors more strongly than MAE.")
print("3. R-squared measures how much variation the model explains.")
print("4. R-squared of 0.6 means the model explains 60% of target variation.")