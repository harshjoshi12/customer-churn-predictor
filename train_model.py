#!/usr/bin/env python
"""Train a baseline customer churn model and save it with its feature columns."""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

df = pd.read_csv("churn_data.csv")

target = "churn"
exclude = ["customer_id", target]
numeric_features = [c for c in df.select_dtypes(include=["number"]).columns if c not in exclude]
categorical_features = [c for c in df.select_dtypes(exclude=["number"]).columns if c not in exclude]

X = df.drop(columns=exclude)
y = df[target]

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

clf = Pipeline(
    steps=[
        ("prep", preprocess),
        ("model", LogisticRegression(max_iter=1000, class_weight='balanced')),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, preds))
print("\nClassification report:\n", classification_report(y_test, preds))
print("ROC AUC:", roc_auc_score(y_test, probs))

# Save model + metadata so the dashboard can load them
artifacts = {
    "model": clf,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "feature_columns": X.columns.tolist(),
}
joblib.dump(artifacts, "churn_model.pkl")
print("Saved churn_model.pkl")
