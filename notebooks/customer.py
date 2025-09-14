# IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import warnings
import joblib

# Ignore the specific UserWarning from sklearn for a cleaner output
warnings.filterwarnings('ignore', category=UserWarning)

# Load CSV (download from Kaggle first)
df = pd.read_csv("..\data\customer.csv")
# Preview dataset
print(df.head())
print(df.info())

# Drop CustomerID (not useful for prediction)
df.drop("customerID", axis=1, inplace=True)
# Convert TotalCharges to numeric (some values are blank)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Encode categorical variables
# You must save the LabelEncoder to use it on new data
le = LabelEncoder()
df["gender"] = le.fit_transform(df["gender"])
# For other categorical columns, use get_dummies
df = pd.get_dummies(df, columns=['Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                                'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                                'DeviceProtection', 'TechSupport', 'StreamingTV', 
                                'StreamingMovies', 'Contract', 'PaperlessBilling', 
                                'PaymentMethod'])

# Features (X) & Target (y)
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Classification Report
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC-AUC
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

# Coefficients of logistic regression
# The feature names are now in the correct order for the scaled array
importance = pd.DataFrame({"Feature": X.columns, "Importance": np.abs(model.coef_[0])}).sort_values(by="Importance", ascending=False)
print(importance.head(10))

# Save model & scaler
joblib.dump(model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# --- REVISED SINGLE SAMPLE PREDICTION ---
# Create a dictionary with sample data that matches your original DataFrame's columns
# This is a sample customer with the same feature names as your training data
new_customer_data = {
    'gender': [1], 'SeniorCitizen': [0], 'tenure': [70], 'MonthlyCharges': [140],
    'TotalCharges': [9000], 'Partner_No': [0], 'Partner_Yes': [1], 'Dependents_No': [0],
    'Dependents_Yes': [1], 'PhoneService_No': [0], 'PhoneService_Yes': [1],
    'MultipleLines_No': [0], 'MultipleLines_No phone service': [0], 'MultipleLines_Yes': [1],
    'InternetService_DSL': [0], 'InternetService_Fiber optic': [1], 'InternetService_No': [0],
    'OnlineSecurity_No': [0], 'OnlineSecurity_No internet service': [0], 'OnlineSecurity_Yes': [1],
    'OnlineBackup_No': [0], 'OnlineBackup_No internet service': [0], 'OnlineBackup_Yes': [1],
    'DeviceProtection_No': [0], 'DeviceProtection_No internet service': [0], 'DeviceProtection_Yes': [1],
    'TechSupport_No': [0], 'TechSupport_No internet service': [0], 'TechSupport_Yes': [1],
    'StreamingTV_No': [0], 'StreamingTV_No internet service': [0], 'StreamingTV_Yes': [1],
    'StreamingMovies_No': [0], 'StreamingMovies_No internet service': [0], 'StreamingMovies_Yes': [1],
    'Contract_Month-to-month': [0], 'Contract_One year': [0], 'Contract_Two year': [1],
    'PaperlessBilling_No': [0], 'PaperlessBilling_Yes': [1], 'PaymentMethod_Bank transfer (automatic)': [1],
    'PaymentMethod_Credit card (automatic)': [0], 'PaymentMethod_Electronic check': [0], 'PaymentMethod_Mailed check': [0]
}

# Create a DataFrame from the sample data
new_customer_df = pd.DataFrame(new_customer_data)

# Align columns to ensure the new data has the exact same columns as the training data
# This is crucial for get_dummies and ensures no warning
new_customer_df = new_customer_df.reindex(columns=X.columns, fill_value=0)

# Scale the new data using the saved scaler
new_customer_scaled = scaler.transform(new_customer_df)

# Predict
prediction = model.predict(new_customer_scaled)
print("Churn Prediction:", "Yes" if prediction[0] == 1 else "No")

