#!/usr/bin/env python
"""Generate a synthetic customer churn dataset for the baseline project."""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000

data = pd.DataFrame({
    "customer_id": range(1, n + 1),
    "tenure_months": np.random.randint(1, 73, size=n),
    "monthly_charges": np.random.uniform(20, 150, size=n).round(2),
    "contract": np.random.choice(["month-to-month", "one-year", "two-year"], size=n, p=[0.55, 0.30, 0.15]),
    "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.5, 0.3, 0.2]),
    "tech_support": np.random.choice(["Yes", "No"], size=n, p=[0.4, 0.6]),
    "payment_method": np.random.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], size=n, p=[0.35, 0.25, 0.20, 0.20]),
    "gender": np.random.choice(["Male", "Female"], size=n, p=[0.5, 0.5]),
})

# Create target: higher churn for month-to-month, low tenure, electronic check, no tech support
churn_prob = (
    0.1
    + 0.02 * (data["tenure_months"] < 12).astype(int)
    + 0.03 * (data["contract"] == "month-to-month").astype(int)
    + 0.01 * (data["payment_method"] == "Electronic check").astype(int)
    - 0.01 * (data["tech_support"] == "Yes").astype(int)
    + 0.005 * (data["monthly_charges"] > 80).astype(int)
)
churn_prob = np.clip(churn_prob, 0, 1)
data["churn"] = (np.random.rand(n) < churn_prob).astype(int)

# Save
data.to_csv("churn_data.csv", index=False)
print("Generated churn_data.csv with", len(data), "rows.")