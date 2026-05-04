import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import numpy as np
import joblib

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("corrosion_risk_score", axis=1)
y = df["corrosion_risk_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_experiment("pipewatch-corrosion-risk-score")

models = {
    "Ridge": Ridge(),
    "GradientBoosting": GradientBoostingRegressor()
}

results = []

best_rmse = float("inf")
best_model_name = None
best_model = None

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        mlflow.log_param("model", name)
        mlflow.log_metrics({"mae": mae, "rmse": rmse, "r2": r2})
        mlflow.set_tag("domain", "oil_&_gas_(midstream)")

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name
            best_model = model

# Save best model
joblib.dump(best_model, "models/best_model.pkl")

# Save JSON
output = {
    "experiment_name": "pipewatch-corrosion-risk-score",
    "models": results,
    "best_model": best_model_name,
    "best_metric_name": "rmse",
    "best_metric_value": best_rmse
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)