import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "scripts"), str(ROOT / "scripts" / "apps")]

import train  # noqa: E402
from predictor import FEATURES, MODEL_FILES, available_models, load_predictor, predict  # noqa: E402


def make_data(n=2000):
    """Small artificial data set: fraud rows are shifted."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    data = pd.DataFrame({f"V{i}": rng.normal(size=n) + 1.5 * y for i in range(1, 29)})
    return data.assign(id=range(n), Amount=rng.uniform(1, 100, n), Class=y)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    data = make_data()
    data.to_csv(folder / "data.csv", index=False)
    train.main(folder / "data.csv", folder / "Models", epochs=2)
    return folder / "Models", data


def test_all_models_are_saved_and_different(trained):
    model_dir, data = trained
    assert set(available_models(model_dir)) == set(MODEL_FILES)
    outputs = [load_predictor(name, model_dir)(data[FEATURES]) for name in MODEL_FILES]
    for i in range(3):
        for j in range(i):
            assert not np.allclose(outputs[i], outputs[j])


@pytest.mark.parametrize("name", MODEL_FILES)
def test_prediction_of_a_row_does_not_depend_on_the_file(trained, name):
    """Fails if the scaler is fitted again on the uploaded file."""
    model_dir, data = trained
    predictor = load_predictor(name, model_dir)
    whole = predict(data.head(50), predictor)["fraud_probability"].iloc[0]
    alone = predict(data.head(1), predictor)["fraud_probability"].iloc[0]
    assert alone == pytest.approx(whole, abs=1e-5)


def test_no_row_is_in_both_train_and_test(tmp_path):
    data = make_data(500)
    pd.concat([data, data]).to_csv(tmp_path / "d.csv", index=False)
    X_train, X_test, _, _ = train.split_data(train.load_data(tmp_path / "d.csv"))
    assert X_train.merge(X_test, on=FEATURES).empty


def test_missing_column_gives_a_clear_error():
    with pytest.raises(ValueError, match="V14"):
        predict(pd.DataFrame({"V4": [0.0]}), None)
