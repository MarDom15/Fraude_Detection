"""Train and save the three fraud detection models.

Usage (from the repository root):
    python scripts/train.py --data data/creditcard_2023.csv

Order of the steps, chosen to keep the test set untouched:
duplicates -> train/test split -> outliers (train only) -> scaling (fitted on train only).
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["V4", "V11", "V12", "V14", "V3"]
TARGET = "Class"
SEED = 42


def load_data(path):
    """Read the CSV and drop rows that repeat the same V1..V28 values."""
    data = pd.read_csv(path)
    v_columns = [c for c in data.columns if c.startswith("V")]
    return data.drop_duplicates(subset=v_columns)


def remove_outliers(X, y):
    """Remove IQR outliers. Call this on the training data only."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    keep = ((X >= q1 - 1.5 * iqr) & (X <= q3 + 1.5 * iqr)).all(axis=1)
    return X[keep], y[keep]


def split_data(data):
    """Split first, then clean the training part."""
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=SEED, stratify=data[TARGET]
    )
    X_train, y_train = remove_outliers(X_train, y_train)
    return X_train, X_test, y_train, y_test


def evaluate(y_test, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    return {
        "precision_fraud": report["1"]["precision"],
        "recall_fraud": report["1"]["recall"],
        "f1_fraud": report["1"]["f1-score"],
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def train_sklearn(X_train, y_train):
    """The scaler is part of each pipeline, so it is saved with the model."""
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED)),
        "random_forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1),
        ),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def train_mlp(X_train, y_train, epochs):
    """Validation uses a part of the training data, never the test set."""
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)
    scaler = StandardScaler().fit(X_train)
    X_fit, X_val, y_fit, y_val = train_test_split(
        scaler.transform(X_train), y_train.to_numpy(), test_size=0.1, random_state=SEED, stratify=y_train
    )
    model = keras.Sequential([
        keras.Input(shape=(len(FEATURES),)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=epochs, batch_size=32, verbose=2)
    return model, scaler


def main(data_path, model_dir="Models", epochs=10):
    model_dir = Path(model_dir)
    model_dir.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = split_data(load_data(data_path))
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    metrics = {}
    for name, model in train_sklearn(X_train, y_train).items():
        joblib.dump(model, model_dir / f"{name}.joblib")
        metrics[name] = evaluate(y_test, model.predict_proba(X_test)[:, 1])

    mlp, scaler = train_mlp(X_train, y_train, epochs)
    mlp.save(model_dir / "mlp.keras")
    joblib.dump(scaler, model_dir / "mlp_scaler.joblib")
    metrics["mlp"] = evaluate(y_test, mlp.predict(scaler.transform(X_test), verbose=0).ravel())

    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-dir", default="Models")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    main(args.data, args.model_dir, args.epochs)
