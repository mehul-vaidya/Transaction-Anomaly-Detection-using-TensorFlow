# Generate 1000 dummy transaction rows and save as CSV

import numpy as np
import pandas as pd

np.random.seed(42)

rows = 1000

# Normal transactions (90%)
normal_rows = int(rows * 0.9)
anomaly_rows = rows - normal_rows

normal_data = {
    "amount": np.random.normal(1200, 400, normal_rows).clip(50, 5000),
    "transaction_count": np.random.randint(1, 5, normal_rows),
    "avg_transaction_value": np.random.normal(400, 150, normal_rows).clip(50, 2000),
    "time_gap_minutes": np.random.randint(10, 120, normal_rows),
    "merchant_risk_score": np.random.uniform(0.02, 0.2, normal_rows),
    "label": np.zeros(normal_rows, dtype=int)
}

# Anomalous transactions (10%)
anomaly_data = {
    "amount": np.random.normal(18000, 4000, anomaly_rows).clip(6000, 50000),
    "transaction_count": np.random.randint(10, 25, anomaly_rows),
    "avg_transaction_value": np.random.normal(1200, 300, anomaly_rows).clip(500, 5000),
    "time_gap_minutes": np.random.randint(1, 5, anomaly_rows),
    "merchant_risk_score": np.random.uniform(0.8, 1.0, anomaly_rows),
    "label": np.ones(anomaly_rows, dtype=int)
}

df = pd.concat([
    pd.DataFrame(normal_data),
    pd.DataFrame(anomaly_data)
]).sample(frac=1).reset_index(drop=True)

df.to_csv("transactions.csv", index=False)
print("transactions.csv with 1000 rows generated")
