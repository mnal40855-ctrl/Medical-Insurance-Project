import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/insurance_cleaned.csv")

# Adaptation of the Section 5 classroom example:
# define High/Low Charges using this dataset's median, not the shopping example's $60.
threshold = df["charges"].median()
X = df[["age"]]
y = (df["charges"] >= threshold).astype(int)  # 0 = Low, 1 = High

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization helps an MLP train more reliably.
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(3,), max_iter=2000, random_state=42)
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("High/Low threshold (median charges):", round(threshold, 2))
print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
print("Confusion Matrix [Low, High]:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))
print(classification_report(y_test, predictions, target_names=["Low", "High"], zero_division=0))
