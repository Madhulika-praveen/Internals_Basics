import pandas as pd
import numpy as np
import mlflow
from sklearn.model_selection import train_test_split, ParameterGrid, KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("corrosion_risk_score", axis=1)
y = df["corrosion_risk_score"]

# Split once (same as Task 1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Parameter grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "learning_rate": [0.05, 0.1, 0.2],
    "max_depth": [3, 5]
}

grid = list(ParameterGrid(param_grid))

kf = KFold(n_splits=3, shuffle=True, random_state=42)

mlflow.set_experiment("pipewatch-corrosion-risk-score")

best_rmse = float("inf")
best_params = None
best_mae = None
best_cv_mae = None

# Parent run
with mlflow.start_run(run_name="tuning-pipewatch"):

    for params in grid:
        cv_mae_scores = []

        with mlflow.start_run(nested=True):

            # Log params
            mlflow.log_params(params)

            # Cross-validation
            for train_idx, val_idx in kf.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                model = GradientBoostingRegressor(**params)
                model.fit(X_tr, y_tr)

                preds = model.predict(X_val)
                mae = mean_absolute_error(y_val, preds)
                cv_mae_scores.append(mae)

            avg_cv_mae = np.mean(cv_mae_scores)

            # Train full model
            model = GradientBoostingRegressor(**params)
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            rmse = np.sqrt(mean_squared_error(y_test, preds))

            # Log metrics
            mlflow.log_metrics({
                "mae": mae,
                "rmse": rmse,
                "cv_mae": avg_cv_mae
            })

            # Track best
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = params
                best_mae = mae
                best_cv_mae = avg_cv_mae

# Save JSON
output = {
    "search_type": "grid",
    "n_folds": 3,
    "total_trials": len(grid),
    "best_params": best_params,
    "best_mae": best_mae,
    "best_cv_mae": best_cv_mae,
    "parent_run_name": "tuning-pipewatch"
}

with open("results/step2_s2.json", "w") as f:
    json.dump(output, f, indent=4)

print("Tuning completed and results saved!")