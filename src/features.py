import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create clean numeric, target, and engineered churn features."""
    out = df.copy()

    if "target" not in out.columns:
        if "Churn" in out.columns:
            if pd.api.types.is_numeric_dtype(out["Churn"]):
                out["target"] = (
                    pd.to_numeric(out["Churn"], errors="coerce")
                    .fillna(0)
                    .astype("int64")
                )
            else:
                out["target"] = (
                    out["Churn"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .eq("yes")
                    .astype("int64")
                )
        elif "churn" in out.columns:
            out["target"] = (
                pd.to_numeric(out["churn"], errors="coerce").fillna(0).astype("int64")
            )

    total_charges = (
        pd.to_numeric(out["TotalCharges"], errors="coerce")
        .astype("float64")
        .fillna(0.0)
    )
    monthly_charges = (
        pd.to_numeric(out["MonthlyCharges"], errors="coerce")
        .astype("float64")
        .fillna(0.0)
    )
    tenure = pd.to_numeric(out["tenure"], errors="coerce").astype("float64").fillna(0.0)

    out["TotalCharges"] = total_charges
    out["MonthlyCharges"] = monthly_charges
    out["tenure"] = tenure

    expected_spend = monthly_charges * tenure
    safe_denom = expected_spend.replace(0.0, np.nan)
    out["charge_ratio"] = (total_charges / safe_denom).fillna(1.0)

    return out
