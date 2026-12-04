import pandas as pd

df = pd.read_csv("data/insurance.csv")
print("Original shape:", df.shape)
print(df.head())
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

for col in ["sex", "smoker", "region"]:
    df[col] = df[col].astype("string").str.strip().str.lower()

for col in ["age", "bmi", "children", "charges"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# The supplied file has no missing values; keep this conditional
# so unexpected invalid values are handled transparently.
for col in ["age", "bmi", "children", "charges"]:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

clean_df = df.drop_duplicates().reset_index(drop=True)
clean_df.to_csv("data/insurance_cleaned.csv", index=False)
print("\nCleaned shape:", clean_df.shape)
print("Remaining duplicates:", clean_df.duplicated().sum())
