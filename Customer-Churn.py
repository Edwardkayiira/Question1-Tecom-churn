import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, roc_curve, auc)

# ==========================================
# PART A: DATA PREPARATION
# ==========================================

# 1. Loading and Investigating Structure
df = pd.read_csv('Customer-Churn.csv')
print("--- Part A: Initial Data Discovery ---")
print(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} features.")
print(df.head(10))
print("\n--- Structural Audit (Feature Types) ---")
print(df.info())

# 2. Handling Missing Values (The "Before and After" Comparison)
# First, convert TotalCharges and find hidden empty strings
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# BEFORE
missing_before = df.isnull().sum().sum()
print(f"\n[TASK 2] Missing values discovered BEFORE handling: {missing_before}")

# Strategy: Removal. 11 rows is < 0.2% of the data. 
# Imputation (mean) could mislead the model for brand new customers.
df.dropna(inplace=True)

# AFTER
missing_after = df.isnull().sum().sum()
print(f"[TASK 2] Missing values AFTER removal: {missing_after}")

# 3. Encoding (Words to Math)
# Choice: Label for Target, One-Hot for Features to prevent artificial "ranking" bias.
le = LabelEncoder()
df['Churn'] = le.fit_transform(df['Churn'])

df_clean = df.drop('customerID', axis=1)
df_encoded = pd.get_dummies(df_clean, drop_first=True)
print("\n--- Sample of Encoded Data ---")
print(df_encoded.head())

# 4. Scaling (Standardization)
# Crucial for distance-based models like k-NN so Tenure and Charges are on the same scale.
scaler = StandardScaler()
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

# 5. Splitting (80/20 Ratio)
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set size: {len(X_train)} | Testing set size: {len(X_test)}")

# ==========================================
# PART B: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# 6. Scatter Plot
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df, x='tenure', y='MonthlyCharges', hue='Churn', alpha=0.5)
plt.title("Relationship: Tenure vs Monthly Charges")
plt.show()

# 7. Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df_encoded.corr(), cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()

# 8. Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(x='Churn', y='tenure', data=df)
plt.title("Tenure Distribution by Churn Status")
plt.show()

# ==========================================
# PART C: MODEL TRAINING
# ==========================================

def train_and_time(model, name):
    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()
    return model, (end - start)

log_reg, t1 = train_and_time(LogisticRegression(), "LogReg")
knn7, t2 = train_and_time(KNeighborsClassifier(n_neighbors=7), "kNN7")
dtree, t3 = train_and_time(DecisionTreeClassifier(max_depth=5), "Decision Tree")

# Comparison Table for Predictions
results_df = pd.DataFrame({
    'Actual': y_test,
    'LogReg': log_reg.predict(X_test),
    'kNN7': knn7.predict(X_test),
    'DTree': dtree.predict(X_test)
})
print("\n--- Model Training Times ---")
print(f"LogReg: {t1:.4f}s | kNN7: {t2:.4f}s | DTree: {t3:.4f}s")

# ==========================================
# PART D: ENSEMBLE LEARNING
# ==========================================

voting_hard = VotingClassifier(estimators=[('lr', log_reg), ('knn', knn7), ('dt', dtree)], voting='hard')
voting_hard.fit(X_train, y_train)

stacking = StackingClassifier(estimators=[('lr', log_reg), ('dt', dtree)], final_estimator=LogisticRegression())
stacking.fit(X_train, y_train)

# ==========================================
# PART E: EVALUATION
# ==========================================

def evaluate(model, name):
    preds = model.predict(X_test)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds)
    }

metrics = pd.DataFrame([
    evaluate(log_reg, "LogReg"),
    evaluate(knn7, "kNN7"),
    evaluate(dtree, "Decision Tree"),
    evaluate(voting_hard, "Hard Voting"),
    evaluate(stacking, "Stacking")
])
print("\n--- Final Performance Metrics ---")
print(metrics)

# 22. Confusion Matrix & ROC Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Confusion Matrix
cm = confusion_matrix(y_test, stacking.predict(X_test))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
ax1.set_title("Confusion Matrix (Stacking)")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, stacking.predict_proba(X_test)[:,1])
ax2.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.2f}")
ax2.plot([0, 1], [0, 1], 'k--')
ax2.set_title("ROC Curve (Stacking)")
ax2.legend()
plt.show()

print("\n--- ALL TASKS COMPLETED ---")