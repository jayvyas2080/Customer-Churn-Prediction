import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# =========================
# Load Dataset
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "telecom_churn.csv")

df = pd.read_csv(data_path)

print("Columns in dataset:")
print(df.columns)

# =========================
# Data Preprocessing
# =========================

# Convert target column to numeric (True/False -> 1/0)
df['Churn'] = df['Churn'].map({True: 1, False: 0})

# Encode categorical columns
label_cols = ['State', 'International plan', 'Voice mail plan']

le = LabelEncoder()
for col in label_cols:
    df[col] = le.fit_transform(df[col])

# Features & Target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =========================
# Model Training
# =========================
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =========================
# Save Model & Scaler
# =========================
joblib.dump(model, os.path.join(BASE_DIR, "churn_model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))

print("Model and scaler saved successfully!")
