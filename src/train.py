from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import engineer_features


def load_data(project_root: Path) -> pd.DataFrame:
    clean_path = project_root / "data" / "processed" / "telco_churn_clean.csv"
    raw_files = list((project_root / "data" / "raw").glob("*.csv"))

    if clean_path.exists():
        df = pd.read_csv(clean_path)
    elif raw_files:
        df = pd.read_csv(raw_files[0])
    else:
        raise FileNotFoundError("No dataset found in data/processed/ or data/raw/.")

    if "TotalCharges" in df.columns and df["TotalCharges"].dtype == "object":
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(
            0.0
        )

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    df = load_data(project_root)
    feat_df = engineer_features(df)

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

    hgb_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", SimpleImputer(strategy="median"), num_cols),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="most_frequent")),
                                    (
                                        "ohe",
                                        OneHotEncoder(
                                            handle_unknown="ignore", sparse_output=False
                                        ),
                                    ),
                                ]
                            ),
                            cat_cols,
                        ),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    random_state=42,
                ),
            ),
        ]
    )

    model_rows = []
    for name, pipe in [
        ("Logistic Regression (balanced)", lr_pipe),
        ("HistGradientBoosting", hgb_pipe),
    ]:
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        model_rows.append(
            {
                "Model": name,
                "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
                "PR-AUC": round(average_precision_score(y_test, probs), 4),
                "Brier Score": round(brier_score_loss(y_test, probs), 4),
            }
        )

    calibrated_lr = CalibratedClassifierCV(estimator=lr_pipe, cv=5, method="sigmoid")
    calibrated_lr.fit(X_train, y_train)
    cal_probs = calibrated_lr.predict_proba(X_test)[:, 1]

    model_rows.append(
        {
            "Model": "Calibrated Logistic Regression",
            "ROC-AUC": round(roc_auc_score(y_test, cal_probs), 4),
            "PR-AUC": round(average_precision_score(y_test, cal_probs), 4),
            "Brier Score": round(brier_score_loss(y_test, cal_probs), 4),
        }
    )

    comparison_df = pd.DataFrame(model_rows)
    print("\n=== Model Comparison ===")
    print(comparison_df.to_string(index=False))

    # Illustrative business assumptions for retention ROI
    retained_months_if_saved = 6
    offer_success_rate = 0.30
    offer_cost_per_user = 250.0

    monthly_charges_test = X_test["MonthlyCharges"].to_numpy()
    actual_churn = y_test.to_numpy() == 1
    expected_value_if_saved = (
        monthly_charges_test * retained_months_if_saved * offer_success_rate
    )

    roi_rows = []
    for thresh in [0.25, 0.35, 0.45, 0.55, 0.65]:
        targeted = cal_probs >= thresh
        n_targeted = int(targeted.sum())
        campaign_cost = n_targeted * offer_cost_per_user
        expected_saved_rev = float(
            np.sum(expected_value_if_saved[targeted & actual_churn])
        )
        net_roi = expected_saved_rev - campaign_cost
        roi_rows.append(
            {
                "Threshold": thresh,
                "Targeted Users": n_targeted,
                "Campaign Cost": round(campaign_cost, 2),
                "Expected Saved Rev": round(expected_saved_rev, 2),
                "Net ROI": round(net_roi, 2),
            }
        )

    roi_df = pd.DataFrame(roi_rows)
    print("\n=== Retention ROI by Threshold (Illustrative Assumptions) ===")
    print(roi_df.to_string(index=False))

    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    roi_df.to_csv(reports_dir / "retention_roi.csv", index=False)
    print(f"\nSaved reports to {reports_dir}")


if __name__ == "__main__":
    main()
