from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "tuned_churn_model.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "churn_preprocessor.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "Customer_Churn_Cleaned.csv"


class ChurnPredictor:
    def __init__(self) -> None:
        artifact = joblib.load(MODEL_PATH)
        self.model = artifact["model"]
        self.threshold = float(artifact["threshold"])
        self.model_name = str(artifact["model_name"])
        self.preprocessor = joblib.load(PREPROCESSOR_PATH)

    def predict(self, customer: pd.DataFrame) -> tuple[float, int]:
        processed = self.preprocessor.transform(customer)
        if hasattr(processed, "toarray"):
            processed = processed.toarray()

        processed_frame = pd.DataFrame(
            processed,
            columns=self.preprocessor.get_feature_names_out(),
        )

        probability = float(self.model.predict_proba(processed_frame)[0, 1])
        prediction = int(probability >= self.threshold)
        return probability, prediction


def load_feature_frame() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    excluded = {
        "Customer ID",
        "Customer Status",
        "Churn Category",
        "Churn Reason",
        "City",
        "Zip Code",
        "Latitude",
        "Longitude",
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue",
        "Churn",
    }

    return df.drop(columns=[column for column in excluded if column in df.columns])
