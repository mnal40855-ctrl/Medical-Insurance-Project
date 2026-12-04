import pandas as pd
import numpy as np

df = pd.read_csv("data/insurance_cleaned.csv")

# Binning: create meaningful age groups
df["age_group"] = pd.cut(
    df["age"],
    bins=[17, 25, 40, 55, np.inf],
    labels=["Young", "Adult", "Middle_Aged", "Older"],
    right=True
)

# Feature transformation: log transform of positively skewed charges
df["log_charges"] = np.log1p(df["charges"])

# One-Hot Encoding for unordered categorical variables
categorical_columns = ["sex", "smoker", "region", "age_group"]
df_encoded = pd.get_dummies(df, columns=categorical_columns, dtype=int)

df_encoded.to_csv("data/insurance_encoded.csv", index=False)
print("Encoded shape:", df_encoded.shape)
print(df_encoded.head())
