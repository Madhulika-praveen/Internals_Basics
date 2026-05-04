import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# -------------------------
# Load datasets
# -------------------------
train_df = pd.read_csv("data/training_data.csv")
new_df = pd.read_csv("data/new_data.csv")

# If new_data has no target column, skip retraining (safety)
if "corrosion_risk_score" not in new_df.columns:
    raise ValueError("new_data.csv must contain target column for retraining")

# Combine
combined_df = pd.concat([train_df, new_df], ignore_index=True)

# -------------------------
# Prepare data
# -------------------------
X_train_old, X_test, y_train_old, y_test = train_test_split(
    train_df.drop("corrosion_risk_score", axis=1),
    train_df["corrosion_risk_score"],
    test_size=0.2,
    random_state=42
)

X_combined = combined_df.drop("corrosion_risk_score", axis=1)
y_combined = combined_df["corrosion_risk_score"]

# -------------------------
# Load champion model
# -------------------------
champion_model = joblib.load("models/best_model.pkl")

# Evaluate champion
champion_preds = champion_model.predict(X_test)
champion_mae = mean_absolute_error(y_test, champion_preds)

# -------------------------
# Retrain model (same type → Ridge)
# -------------------------
retrained_model = Ridge()
retrained_model.fit(X_combined, y_combined)

# Evaluate retrained model on SAME test set
retrained_preds = retrained_model.predict(X_test)
retrained_mae = mean_absolute_error(y_test, retrained_preds)

# -------------------------
# Compare
# -------------------------
improvement = champion_mae - retrained_mae

if improvement > 0:
    action = "promoted"
    joblib.dump(retrained_model, "models/best_model.pkl")  # overwrite
else:
    action = "kept_champion"

# -------------------------
# Save JSON
# -------------------------
output = {
    "original_data_rows": len(train_df),
    "new_data_rows": len(new_df),
    "combined_data_rows": len(combined_df),
    "champion_mae": champion_mae,
    "retrained_mae": retrained_mae,
    "improvement": improvement,
    "min_improvement_threshold": 0,
    "action": action,
    "comparison_metric": "mae"
}

with open("results/step4_s8.json", "w") as f:
    json.dump(output, f, indent=4)

print("Retraining completed!")