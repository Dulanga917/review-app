# app.py
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from flask_cors import CORS
import re

def simple_preprocessor(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)                # remove urls
    text = re.sub(r'[^a-z0-9\s]', ' ', text)            # keep alphanumerics
    text = re.sub(r'\s+', ' ', text).strip()
    return text

app = Flask(__name__)
CORS(app)

# Load the trained pipeline (must have been created by train.py)
MODEL_PATH = "review_pipeline.pkl"
model = joblib.load(MODEL_PATH)
print("Loaded model:", MODEL_PATH)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    # Accept either JSON keys or fallback defaults
    review_text = data.get("review_text", "")
    num_helpful_votes = data.get("num_helpful_votes", 0)
    user_age = data.get("user_age", 0)

    # Build dataframe with same columns the pipeline expects
    input_df = pd.DataFrame([{
        "review_text": review_text,
        "num_helpful_votes": float(num_helpful_votes),
        "user_age": float(user_age)
    }])

    # Prediction & probability (probability for positive class)
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else None

    label = "positive" if int(pred) == 1 else "negative"
    return jsonify({
        "prediction": label,
        "probability": float(proba) if proba is not None else None
    })

if __name__ == "__main__":
    # for local dev
    app.run(host="127.0.0.1", port=5000, debug=True)
