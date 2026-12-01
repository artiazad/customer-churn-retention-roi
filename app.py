from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import engineer_features

st.set_page_config(page_title="Customer Churn & Retention ROI", layout="wide")
st.title("Customer Churn & Retention ROI")
st.caption("Calibrated churn probabilities + threshold-based retention ROI simulator")

project_root = Path(__file__).resolve().parent
clean_path = project_root / "data" / "processed" / "telco_churn_clean.csv"
raw_files = list((project_root / "data" / "raw").glob("*.csv"))

if clean_path.exists():
    df = pd.read_csv(clean_path)
elif raw_files:
    df = pd.read_csv(raw_files[0])
else:
    st.error("Dataset not found in data/processed/ or data/raw/.")
    st.stop()

if "TotalCharges" in df.columns and df["TotalCharges"].dtype == "object":
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)


@st.cache_data
def get_scored_test_set(data: pd.DataFrame):
    feat_df = engineer_features(data)
    X = feat_df.drop(columns=["Churn", "target", "customerID"], errors="ignore")
    y = feat_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    lr_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="median")),
                                    ("sc", StandardScaler()),
                                ]
                            ),
                            num_cols,
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="most_frequent")),
                                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                                ]
                            ),
                            cat_cols,
                        ),
                    ]
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )

    calibrated_lr = CalibratedClassifierCV(estimator=lr_pipe, cv=5, method="sigmoid")
    calibrated_lr.fit(X_train, y_train)
    probs = calibrated_lr.predict_proba(X_test)[:, 1]
    return X_test["MonthlyCharges"].to_numpy(), y_test.to_numpy() == 1, probs


st.sidebar.header("Retention Assumptions (Illustrative)")
retained_months = st.sidebar.slider("Expected Retained Months", 1, 24, 6)
offer_success_rate = st.sidebar.slider("Offer Success Rate", 0.05, 0.80, 0.30, 0.05)
offer_cost = st.sidebar.number_input(
    "Offer Cost per Targeted User", min_value=0.0, value=250.0, step=10.0
)

monthly_charges, actual_churn, probs = get_scored_test_set(df)
expected_value_if_saved = monthly_charges * retained_months * offer_success_rate

thresholds = [0.25, 0.35, 0.45, 0.55, 0.65]
rows = []
for t in thresholds:
    targeted = probs >= t
    n_targeted = int(targeted.sum())
    cost = n_targeted * offer_cost
    saved_rev = float(np.sum(expected_value_if_saved[targeted & actual_churn]))
    rows.append(
        {
            "Threshold": t,
            "Targeted Users": n_targeted,
            "Campaign Cost": round(cost, 2),
            "Expected Saved Rev": round(saved_rev, 2),
            "Net ROI": round(saved_rev - cost, 2),
        }
    )

st.dataframe(pd.DataFrame(rows), use_container_width=True)
