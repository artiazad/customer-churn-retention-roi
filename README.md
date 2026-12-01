# Customer Churn Prediction & Retention ROI Simulator

An end-to-end machine learning project that predicts customer churn using calibrated probabilities and translates model predictions into actionable financial decisions via an interactive retention campaign ROI simulator.

**Live Demo:** [Open Interactive Streamlit App](https://customer-churn-retention-roi-mwmf6j4cz8tdk4oeaex9xv.streamlit.app/)

## Business Problem & Approach
Standard churn models stop at classification metrics (accuracy or ROC-AUC), leaving marketing and retention teams unsure which customers are profitable to target. This project bridges modeling and unit economics:
1. **Probability Calibration:** Uses calibrated Logistic Regression so predicted probabilities reflect true churn risk rather than uncalibrated scores.
2. **ROI-Driven Threshold Optimization:** Evaluates intervention economics—campaign offer cost, retention lift/success rate, and Customer Lifetime Value (CLV)—to identify the probability threshold that maximizes net profit.

## Model Performance
- **ROC-AUC:** `0.8455`
- **Brier Score:** `0.1363` (well-calibrated probability estimates)

## Project Structure
```text
├── app.py                # Interactive Streamlit Retention ROI simulator
├── src/
│   ├── features.py       # Numeric cleaning, target mapping & feature engineering
│   └── train.py          # Model training & probability calibration pipeline
├── notebooks/            # Exploratory analysis & model validation
├── reports/              # Evaluation artifacts and metrics
└── requirements.txt      # Reproducible Python dependencies