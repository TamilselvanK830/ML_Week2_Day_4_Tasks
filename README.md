Task 1: Metrics on Imbalanced Data

Objective

Understand how imbalanced datasets affect classification performance and evaluate models using different classification metrics.

Requirements Completed

Created an imbalanced dataset using make_classification().

Used weights=[0.95, 0.05] to create class imbalance.

Trained a model that always predicts the majority class.

Calculated Accuracy, Precision, Recall, and F1 Score.

Trained Logistic Regression.

Generated a classification report and confusion matrix.

Applied class_weight='balanced'.

Compared model performance.

Visualizations

Dataset Distribution

Majority Model Metrics

Logistic Regression Confusion Matrix

Balanced Model Confusion Matrix

Model Comparison

Task 2: ROC Curve and AUC

Objective

Evaluate classification models using ROC curves, AUC scores, and Precision-Recall curves.

Requirements Completed

Trained Logistic Regression.

Trained Random Forest Classifier.

Trained XGBoost Classifier.

Used predict_proba() to obtain prediction probabilities.

Generated ROC curves for all three models.

Calculated AUC scores.

Found a probability threshold that achieves at least 80% recall, when available.

Calculated precision at the selected threshold.

Generated a Precision-Recall curve.

Compared model performance using AUC and F1 Score.

Visualizations

ROC Curve Comparison

Precision-Recall Curve

Task 3: Regression Metrics

Objective

Evaluate regression models by comparing actual and predicted values using different regression metrics.

Dataset

California Housing Dataset

Loaded using:

from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()

Requirements Completed

Loaded the California Housing dataset.

Split the dataset into 80% training and 20% testing.

Trained Linear Regression.

Trained Random Forest Regressor.

Created a mean prediction baseline.

Calculated MAE, RMSE, and R-squared for all models.

Compared model performance using a results table.

Generated predicted vs actual plots.

Generated residual analysis plots.

Visualizations

Predicted vs Actual Values

Residual Analysis

Regression Metrics Explanation

MAE measures the average absolute prediction error.

RMSE penalizes large errors more strongly than MAE.

R-squared measures how much variation the model explains.

R-squared of 0.6 means the model explains 60% of target variation.

Task 4: Hyperparameter Tuning

Objective

Improve Random Forest model performance by finding suitable hyperparameters using Grid Search and Randomized Search.

Requirements Completed

Created a classification dataset using make_classification().

Split the dataset into training and testing sets.

Created a Random Forest Classifier.

Applied GridSearchCV with cv=5 and scoring='f1'.

Tuned:

n_estimators

max_depth

min_samples_leaf

Applied RandomizedSearchCV with n_iter=20.

Compared execution time and best F1 scores.

Printed best_params_ and best_score_.

Displayed cross-validation results using Pandas DataFrames.

Evaluated the selected model once on the test set.
