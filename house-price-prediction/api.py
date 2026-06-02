from flask import Flask, request, jsonify
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

# Load model and features from script directory
BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR / "model.pkl"
features_path = BASE_DIR / "features.pkl"

if not model_path.exists() or not features_path.exists():
    raise FileNotFoundError(
        f"Missing model or features file. Expected {model_path} and {features_path}. "
        "Run train_model.py from the house-price-prediction directory first."
    )

model = joblib.load(model_path)
features = joblib.load(features_path)

@app.route("/")
def home():
    return "House Price Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    input_data = pd.DataFrame([data])

    # Ensure correct column order
    input_data = input_data[features]

    prediction = model.predict(input_data)[0]

    return jsonify({
        "predicted_price": float(prediction)
    })

if __name__ == "__main__":
    app.run(debug=True)

# python "house-price-prediction\api.py"