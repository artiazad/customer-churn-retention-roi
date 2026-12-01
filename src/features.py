import numpy as np
import pandas as pd


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()

    if "Churn" in out.columns and "target" not in out.columns:
        out["target"] = (out["Churn"] == "Yes").astype(int)

    out["tenure_group"] = pd.cut(
        out["tenure"],
        bins=[-1, 6, 24, 120],
        labels=["0-6m", "7-24m", "25m+"],
    ).astype(str)

    expected_spend = out["tenure"] * out["MonthlyCharges"]
    out["charge_ratio"] = np.where(
        expected_spend > 0,
        out["TotalCharges"] / expected_spend,
        1.0,
    )

    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    present_addons = [c for c in addon_cols if c in out.columns]
    out["num_addons"] = (out[present_addons] == "Yes").sum(axis=1)

    out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    out["is_electronic_check"] = (out["PaymentMethod"] == "Electronic check").astype(
        int
    )

    return out
