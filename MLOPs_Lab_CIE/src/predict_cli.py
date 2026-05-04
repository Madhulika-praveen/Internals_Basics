import argparse
import numpy as np
import joblib

# Load model
model = joblib.load("models/best_model.pkl")

# Argument parser
parser = argparse.ArgumentParser()

parser.add_argument("--pipe_age_years", type=float, required=True)
parser.add_argument("--flow_rate_lph", type=float, required=True)
parser.add_argument("--moisture_pct", type=float, required=True)
parser.add_argument("--wall_thickness_mm", type=float, required=True)

args = parser.parse_args()

# Convert input to array
features = np.array([[
    args.pipe_age_years,
    args.flow_rate_lph,
    args.moisture_pct,
    args.wall_thickness_mm
]])

# Predict
prediction = model.predict(features)[0]

print(prediction)