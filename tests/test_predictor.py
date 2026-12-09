from pathlib import Path

import pandas as pd

from src.predict import ChurnPredictor, load_feature_frame


def test_feature_frame_contains_no_target_or_identifier_columns():
    frame = load_feature_frame()

    forbidden = {"Churn", "Customer ID", "Customer Status"}
    assert forbidden.isdisjoint(frame.columns)
    assert frame.shape[1] > 0


def test_predictor_returns_valid_probability_and_binary_prediction():
    predictor = ChurnPredictor()
    frame = load_feature_frame()

    customer = frame.iloc[[0]].copy()
    probability, prediction = predictor.predict(customer)

    assert 0.0 <= probability <= 1.0
    assert prediction in (0, 1)


def test_project_artifacts_exist():
    root = Path(__file__).resolve().parents[1]

    assert (root / "models" / "tuned_churn_model.pkl").exists()
    assert (root / "models" / "churn_preprocessor.pkl").exists()
    assert (root / "data" / "model_optimization_summary.csv").exists()
