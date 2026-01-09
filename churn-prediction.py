import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("data/telco_churn.csv")

# -----------------------------
# Standardize Column Names
# -----------------------------
df.columns = df.columns.str.strip().str.replace(" ", "").str.lower()

print("Columns after standardization:\n", df.columns)

# -----------------------------
# Fix TotalCharges
# -----------------------------
df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
df["totalcharges"] = df["totalcharges"].fillna(df["totalcharges"].median())


# -----------------------------
# Drop Irrelevant Columns (SAFE)
# -----------------------------
drop_cols = [
    "customerid", "count", "country", "state", "city", "zipcode",
    "latlong", "latitude", "longitude", "churnlabel",
    "churnscore", "cltv", "churnreason"
]

df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# -----------------------------
# Target Variable
# -----------------------------
print("\nChurn value distribution:")
print(df["churn"].value_counts())


# -----------------------------
# Encode Categorical Features
# -----------------------------
encoder = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = encoder.fit_transform(df[col])

# -----------------------------
# Train-Test Split
# -----------------------------
X = df.drop("churn", axis=1)
y = df["churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Logistic Regression
# -----------------------------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_preds = lr.predict(X_test)
lr_probs = lr.predict_proba(X_test)[:, 1]

print("\nLogistic Regression Results")
print("Accuracy:", accuracy_score(y_test, lr_preds))
print("ROC-AUC:", roc_auc_score(y_test, lr_probs))
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_preds))
print(classification_report(y_test, lr_preds))

# -----------------------------
# Random Forest
# -----------------------------
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

rf_preds = rf.predict(X_test)
rf_probs = rf.predict_proba(X_test)[:, 1]

print("\nRandom Forest Results")
print("Accuracy:", accuracy_score(y_test, rf_preds))
print("ROC-AUC:", roc_auc_score(y_test, rf_probs))
from xgboost import XGBClassifier

# -----------------------------
# XGBoost Model
# -----------------------------
xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train, y_train)

xgb_preds = xgb.predict(X_test)
xgb_probs = xgb.predict_proba(X_test)[:, 1]

print("\nXGBoost Results")
print("Accuracy:", accuracy_score(y_test, xgb_preds))
print("ROC-AUC:", roc_auc_score(y_test, xgb_probs))
print("Confusion Matrix:\n", confusion_matrix(y_test, xgb_preds))
print(classification_report(y_test, xgb_preds))

importances = xgb.feature_importances_
features = X.columns

plt.figure(figsize=(8, 6))
plt.barh(features, importances)
plt.title("XGBoost – Key Churn Drivers")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()


# -----------------------------
# Feature Importance Plo
# -----------------------------
importances = rf.feature_importances_
features = X.columns

plt.figure(figsize=(8, 6))
plt.barh(features, importances)
plt.title("Key Churn Drivers")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()