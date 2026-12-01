total_charges = (
    pd.to_numeric(out["TotalCharges"], errors="coerce").astype("float64").fillna(0.0)
)
monthly_charges = (
    pd.to_numeric(out["MonthlyCharges"], errors="coerce").astype("float64").fillna(0.0)
)
tenure = pd.to_numeric(out["tenure"], errors="coerce").astype("float64").fillna(0.0)

expected_spend = monthly_charges * tenure
safe_denom = expected_spend.replace(0.0, np.nan)
out["charge_ratio"] = (total_charges / safe_denom).fillna(1.0)
