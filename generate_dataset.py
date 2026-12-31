import pandas as pd
import numpy as np
import os

np.random.seed(42)

total = 10000

data = {
    "amount": np.random.exponential(2000, total),
    "transaction_hour": np.random.randint(0, 24, total),
    "location_mismatch": np.random.randint(0, 2, total),
    "device_change": np.random.randint(0, 2, total),
    "failed_attempts": np.random.randint(0, 6, total),
    "transaction_frequency": np.random.randint(1, 15, total),
    "account_age": np.random.randint(1, 1500, total),
    "international": np.random.randint(0, 2, total)
}

df = pd.DataFrame(data)

# Generate simulated fraud labels
risk = (
    (df["amount"] > 10000).astype(int) * 2 +
    df["location_mismatch"] * 2 +
    df["device_change"] * 2 +
    (df["failed_attempts"] >= 3).astype(int) * 2 +
    (df["transaction_frequency"] > 10).astype(int) +
    (df["account_age"] < 30).astype(int) +
    df["international"]
)

probability = 1 / (1 + np.exp(-(risk - 5)))

df["fraud"] = (
    np.random.random(total) < probability
).astype(int)

os.makedirs("dataset", exist_ok=True)

df.to_csv(
    "dataset/transactions.csv",
    index=False
)

print("Dataset generated successfully!")
print(df.head())

print("\nFraud Distribution:")
print(df["fraud"].value_counts())