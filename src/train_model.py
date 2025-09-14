# train_model.py 
# Train a churn model on the Telco Customer Churn dataset and save a single pipeline.pkl 
import pandas as pd 
import numpy as np 
from pathlib import Path 
from sklearn.model_selection import train_test_split 
from sklearn.compose import ColumnTransformer  
from sklearn.preprocessing import OneHotEncoder, StandardScaler 
from sklearn.impute import SimpleImputer 
from sklearn.linear_model import LogisticRegression 
from sklearn.pipeline import Pipeline 
from sklearn.metrics import classification_report, roc_auc_score 
import joblib 
# 1) Load data 
# Download the dataset from Kaggle and place as "Telco-Customer-Churn.csv" 
df = pd.read_csv("..\data\customer.csv") 
# Fix types 
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce") 
# Target 
y = (df["Churn"] == "Yes").astype(int) 
# Drop id/target 
X = df.drop(columns=["customerID", "Churn"]) 
# 2) Columns by type 
numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"] 
categorical_features = [c for c in X.columns if c not in numeric_features] 
# 3) Preprocess & model 
numeric_pipe = Pipeline( 
steps=[ 
("imputer", SimpleImputer(strategy="median")), 
("scaler", StandardScaler()) 
] 
) 
categorical_pipe = Pipeline( 
steps=[ 
("imputer", SimpleImputer(strategy="most_frequent")), 
("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)) 
] 
) 
preprocess = ColumnTransformer( 
transformers=[ 
("num", numeric_pipe, numeric_features), 
("cat", categorical_pipe, categorical_features), 
] 
) 
model = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=None) 
clf = Pipeline( 
steps=[ 
("preprocess", preprocess), 
("model", model) 
] 
) 
# 4) Train / Eval 
X_train, X_test, y_train, y_test = train_test_split( 
X, y, test_size=0.2, stratify=y, random_state=42 
) 
clf.fit(X_train, y_train) 
y_prob = clf.predict_proba(X_test)[:, 1] 
print(classification_report(y_test, (y_prob >= 0.5).astype(int))) 
print("ROC-AUC:", roc_auc_score(y_test, y_prob)) 
# 5) Save pipeline 
Path("artifacts").mkdir(exist_ok=True) 
joblib.dump(clf, "artifacts/pipeline.pkl") 
print("Saved model to artifacts/pipeline.pkl")
