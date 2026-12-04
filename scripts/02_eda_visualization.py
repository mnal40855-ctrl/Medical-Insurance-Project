import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv("data/insurance_cleaned.csv")
Path("outputs").mkdir(exist_ok=True)

# Histogram: distribution of charges
plt.figure(figsize=(7, 4))
plt.hist(df["charges"], bins=20, edgecolor="white")
plt.xlabel("Insurance Charges")
plt.ylabel("Number of People")
plt.title("Distribution of Medical Insurance Charges")
plt.tight_layout()
plt.savefig("outputs/charges_histogram.png")
plt.close()

# Bar chart: average charges by smoker status
plt.figure(figsize=(7, 4))
df.groupby("smoker")["charges"].mean().plot(kind="bar")
plt.ylabel("Average Charges")
plt.title("Average Insurance Charges by Smoking Status")
plt.tight_layout()
plt.savefig("outputs/average_charges_by_smoker.png")
plt.close()

# Scatter plot: age vs charges
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x="age", y="charges", hue="smoker")
plt.title("Age vs Insurance Charges")
plt.tight_layout()
plt.savefig("outputs/age_vs_charges.png")
plt.close()

# Box plot: charges by region
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="region", y="charges")
plt.title("Insurance Charges by Region")
plt.tight_layout()
plt.savefig("outputs/charges_by_region.png")
plt.close()

# Correlation heatmap for numeric fields
plt.figure(figsize=(6, 4))
sns.heatmap(df[["age", "bmi", "children", "charges"]].corr(),
            annot=True, cmap="BrBG", vmin=-1, vmax=1)
plt.title("Numeric Feature Correlation")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("EDA charts saved in outputs/")
