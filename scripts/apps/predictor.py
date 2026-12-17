"""Load a saved model with the scaler fitted during training, and predict."""
from pathlib import Path

import joblib

FEATURES = ["V4", "V11", "V12", "V14", "V3"]
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "MLP (Keras)": "mlp.keras",
}


def available_models(model_dir):
    return [name for name, file in MODEL_FILES.items() if (Path(model_dir) / file).exists()]


def load_predictor(name, model_dir):
    """Return a function: DataFrame -> fraud probabilities."""
    path = Path(model_dir) / MODEL_FILES[name]
    if path.suffix == ".keras":
        from tensorflow import keras

        model = keras.models.load_model(path)
        scaler = joblib.load(Path(model_dir) / "mlp_scaler.joblib")
        return lambda X: model.predict(scaler.transform(X), verbose=0).ravel()
    model = joblib.load(path)  # pipeline: scaler + model
    return lambda X: model.predict_proba(X)[:, 1]


def predict(data, predictor):
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    result = data.copy()
    result["fraud_probability"] = predictor(data[FEATURES])
    result["prediction"] = (result["fraud_probability"] >= 0.5).astype(int)
    return result
