from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.predict import ChurnPredictor, load_feature_frame


st.set_page_config(
    page_title="Telco Churn Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource
def get_predictor() -> ChurnPredictor:
    return ChurnPredictor()


@st.cache_data
def get_feature_frame() -> pd.DataFrame:
    return load_feature_frame()


@st.cache_data
def get_model_results() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parent
    frame = pd.read_csv(project_root / "data" / "model_optimization_summary.csv")
    return frame


predictor = get_predictor()
feature_frame = get_feature_frame()

st.title("Telco customer churn intelligence")
st.caption("Data-driven customer retention using a tuned machine-learning model")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Model", predictor.model_name, border=True)
with col2:
    st.metric("Churn threshold", f"{predictor.threshold:.2f}", border=True)
with col3:
    optimization = get_model_results()
    tuned_row = optimization.loc[optimization["Type"] == "Tuned"]
    st.metric(
        "Test ROC-AUC",
        f"{float(tuned_row.iloc[0]['ROC_AUC']):.4f}",
        border=True,
    )

st.subheader("Customer profile")
st.caption("Enter customer details to estimate the probability of churn.")

numeric_columns = feature_frame.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = feature_frame.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

with st.form("customer_prediction"):
    tabs = st.tabs(["Account", "Services", "Billing"])

    values: dict[str, object] = {}

    account_terms = (
        "Age", "Gender", "Married", "Number of Dependents",
        "Tenure in Months", "Number of Referrals", "Contract",
    )
    account_columns = [column for column in account_terms if column in feature_frame.columns]
    remaining_columns = [column for column in feature_frame.columns if column not in account_columns]

    service_terms = (
        "Internet Type", "Phone Service", "Multiple Lines", "Online Security",
        "Online Backup", "Device Protection Plan", "Premium Tech Support",
        "Streaming TV", "Streaming Movies", "Streaming Music", "Unlimited Data",
    )
    service_columns = [column for column in service_terms if column in remaining_columns]
    remaining_columns = [column for column in remaining_columns if column not in service_columns]

    with tabs[0]:
        account_layout = st.columns(2)
        for index, column in enumerate(account_columns):
            with account_layout[index % 2]:
                if column in numeric_columns:
                    series = feature_frame[column].dropna()
                    values[column] = st.number_input(
                        column,
                        min_value=float(series.min()),
                        max_value=float(series.max()),
                        value=float(series.median()),
                    )
                else:
                    options = sorted(feature_frame[column].dropna().astype(str).unique().tolist())
                    default = str(feature_frame[column].mode().iloc[0]) if len(options) else ""
                    values[column] = st.selectbox(column, options, index=options.index(default) if default in options else 0)

    with tabs[1]:
        service_layout = st.columns(2)
        for index, column in enumerate(service_columns):
            with service_layout[index % 2]:
                if column in numeric_columns:
                    series = feature_frame[column].dropna()
                    values[column] = st.number_input(
                        column,
                        min_value=float(series.min()),
                        max_value=float(series.max()),
                        value=float(series.median()),
                    )
                else:
                    options = sorted(feature_frame[column].dropna().astype(str).unique().tolist())
                    default = str(feature_frame[column].mode().iloc[0]) if len(options) else ""
                    values[column] = st.selectbox(column, options, index=options.index(default) if default in options else 0)

    with tabs[2]:
        billing_layout = st.columns(2)
        for index, column in enumerate(remaining_columns):
            with billing_layout[index % 2]:
                if column in numeric_columns:
                    series = feature_frame[column].dropna()
                    values[column] = st.number_input(
                        column,
                        min_value=float(series.min()),
                        max_value=float(series.max()),
                        value=float(series.median()),
                    )
                else:
                    options = sorted(feature_frame[column].dropna().astype(str).unique().tolist())
                    default = str(feature_frame[column].mode().iloc[0]) if len(options) else ""
                    values[column] = st.selectbox(column, options, index=options.index(default) if default in options else 0)

    submitted = st.form_submit_button("Predict churn risk", width="stretch")

if submitted:
    customer = pd.DataFrame([values], columns=feature_frame.columns)

    probability, prediction = predictor.predict(customer)

    st.subheader("Prediction")
    risk_columns = st.columns(2)

    with risk_columns[0]:
        st.metric("Churn probability", f"{probability:.1%}", border=True)
    with risk_columns[1]:
        if prediction == 1:
            st.error("High churn risk", icon=":material/warning:")
        else:
            st.success("Low churn risk", icon=":material/check_circle:")

    st.progress(min(max(probability, 0.0), 1.0), text=f"Risk score: {probability:.1%}")

    st.caption(
        "The threshold used for the final prediction is tuned on cross-validated training results. "
        "This application supports decision support and should not replace human judgment."
    )
