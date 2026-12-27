"""
Customer Churn Prediction
--------------------------
Goal: Predict whether a telecom customer will churn (leave the service)
based on their account details and usage behavior.

Pipeline: Data generation -> EDA -> Preprocessing -> Model training
(Logistic Regression vs Random Forest) -> Evaluation -> Feature importance

Author: Pasalapudi Greeshma Sri
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

sns.set_style("whitegrid")
np.random.seed(42)

# -----------------------------------------------------------------------
# 1. CREATE DATASET
# -----------------------------------------------------------------------
# In a real project you'd load this with pd.read_csv("Telco-Customer-Churn.csv")
# Here we simulate a realistic version so the script runs standalone.

n = 2000

tenure = np.random.randint(0, 72, n)                       # months with company
monthly_charges = np.round(np.random.uniform(18, 120, n), 2)
contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
tech_support = np.random.choice(["Yes", "No"], n, p=[0.4, 0.6])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
)
senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], n, p=[0.5, 0.5])
total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, n), 2)
total_charges = np.clip(total_charges, 0, None)

# Build churn probability from realistic risk factors, then sample actual churn
risk = (
    (contract == "Month-to-month") * 0.35
    + (tenure < 12) * 0.25
    + (internet_service == "Fiber optic") * 0.15
    + (tech_support == "No") * 0.15
    + (payment_method == "Electronic check") * 0.10
    + (monthly_charges > 80) * 0.10
    - (tenure > 48) * 0.20
)
churn_prob = np.clip(0.15 + risk, 0.02, 0.95)
churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "contract": contract,
    "internet_service": internet_service,
    "tech_support": tech_support,
    "payment_method": payment_method,
    "senior_citizen": senior_citizen,
    "partner": partner,
    "churn": churn
})

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nChurn distribution:\n{df['churn'].value_counts(normalize=True).round(3)}")
print(f"\nMissing values: {df.isnull().sum().sum()} total")

# -----------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

sns.countplot(data=df, x="churn", ax=axes[0, 0], palette=["#4C72B0", "#DD8452"])
axes[0, 0].set_title("Churn Distribution (0 = Stayed, 1 = Churned)")

sns.boxplot(data=df, x="churn", y="tenure", ax=axes[0, 1], palette=["#4C72B0", "#DD8452"])
axes[0, 1].set_title("Tenure vs Churn")

sns.countplot(data=df, x="contract", hue="churn", ax=axes[1, 0], palette=["#4C72B0", "#DD8452"])
axes[1, 0].set_title("Contract Type vs Churn")
axes[1, 0].tick_params(axis="x", rotation=15)

sns.boxplot(data=df, x="churn", y="monthly_charges", ax=axes[1, 1], palette=["#4C72B0", "#DD8452"])
axes[1, 1].set_title("Monthly Charges vs Churn")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=120)
print("\nSaved: eda_overview.png")

# -----------------------------------------------------------------------
# 3. PREPROCESSING
# -----------------------------------------------------------------------
df_model = df.copy()

label_cols = ["contract", "internet_service", "tech_support", "payment_method", "partner"]
encoders = {}
for col in label_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    encoders[col] = le

X = df_model.drop("churn", axis=1)
y = df_model["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# -----------------------------------------------------------------------
# 4. MODEL TRAINING — comparing two models
# -----------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
}

results = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probs),
        "preds": preds,
        "probs": probs,
        "model": model
    }

# -----------------------------------------------------------------------
# 5. EVALUATION
# -----------------------------------------------------------------------
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
comparison = pd.DataFrame({
    name: {k: round(v, 3) for k, v in res.items() if k in
           ["accuracy", "precision", "recall", "f1", "roc_auc"]}
    for name, res in results.items()
}).T
print(comparison)

best_model_name = comparison["roc_auc"].idxmax()
print(f"\nBest model by ROC-AUC: {best_model_name}")

print(f"\nClassification report ({best_model_name}):")
print(classification_report(y_test, results[best_model_name]["preds"]))

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["preds"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
    ax.set_title(f"{name}\nConfusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=120)
print("\nSaved: confusion_matrices.png")

# ROC curves
plt.figure(figsize=(6, 5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["probs"])
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=120)
print("Saved: roc_curve.png")

# -----------------------------------------------------------------------
# 6. FEATURE IMPORTANCE (Random Forest)
# -----------------------------------------------------------------------
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(7, 5))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
print("Saved: feature_importance.png")

print("\nTop features driving churn:")
print(importances.head(5).round(3))

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
