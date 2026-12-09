# Telco Customer Churn Prediction

A production-oriented machine learning project for identifying customers at high risk of churn. The project includes end-to-end analysis, preprocessing, baseline model benchmarking, cross-validation, hyperparameter tuning, threshold optimization, and a deployable Streamlit application.

## Live application

**Try it here:** [Telco Churn Intelligence on Streamlit](https://telecom-customer-churn-prediction-dkzjmh8mnwhtw3murf6lnk.streamlit.app/)

To deploy your own copy on Streamlit Community Cloud, select:

- **Main file:** `streamlit_app.py`
- **Python requirements:** `requirements.txt`

## Project overview

The tuned Random Forest model improves test ROC-AUC from **0.9320** to **0.9374**. The final classification threshold is **0.39**, selected using cross-validated training predictions to optimize F1 score.

| Metric | Baseline | Tuned |
|---|---:|---:|
| ROC-AUC | 0.9320 | 0.9374 |
| Test accuracy | — | 87% |
| Churn recall | — | 81% |

## Repository structure

```text
.
├── streamlit_app.py
├── src/
│   └── predict.py
├── models/
│   ├── churn_preprocessor.pkl
│   └── tuned_churn_model.pkl
├── data/
│   ├── Customer_Churn_Cleaned.csv
│   └── model_optimization_summary.csv
├── tests/
│   └── test_predictor.py
├── .streamlit/
│   └── config.toml
├── Telco_Churn_Prediction.ipynb
├── requirements.txt
└── README.md
```

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

## Run tests

```powershell
python -m pytest tests -q
```

## Deployment

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud and create a new app.
3. Select the GitHub repository and set the main file to `streamlit_app.py`.
4. Use `requirements.txt` for dependencies.
5. Deploy.

## Responsible use

The application provides decision support for customer retention. Predictions should be reviewed alongside customer context, business rules, and privacy requirements. The model can reflect biases present in historical data and should be monitored after deployment.

## License

MIT License. See `LICENSE`.
