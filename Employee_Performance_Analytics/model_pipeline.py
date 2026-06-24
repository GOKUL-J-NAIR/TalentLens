"""
Modules 2-6: Data Preprocessing, EDA, Feature Engineering, Model Training, Model Evaluation
Saves trained models, encoders, and scalers for the Flask app.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os, json
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
import joblib

# ═══════════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════════
df = pd.read_csv("dataset/employee_data.csv")
print(f"Loaded dataset: {df.shape}")

# ═══════════════════════════════════════════════════════════════════
#  MODULE 2: DATA PREPROCESSING
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODULE 2: DATA PREPROCESSING")
print("="*60)

# 2a – Missing Values
print(f"\nMissing values BEFORE:\n{df.isnull().sum()[df.isnull().sum()>0]}")
num_cols = df.select_dtypes(include=[np.number]).columns
for c in num_cols:
    df[c].fillna(df[c].median(), inplace=True)
cat_cols = df.select_dtypes(include=["object"]).columns
for c in cat_cols:
    df[c].fillna(df[c].mode()[0], inplace=True)
print(f"\nMissing values AFTER:\n{df.isnull().sum().sum()} total")

# 2b – Remove Duplicates
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"\nDuplicates removed: {before - after}  (rows: {before} → {after})")

# 2c – Encode Categorical Features
label_encoders = {}
categorical_features = ["Gender", "Department", "Job_Role", "Education_Level",
                        "Previous_Performance_Rating"]
for col in categorical_features:
    le = LabelEncoder()
    df[col + "_Enc"] = le.fit_transform(df[col])
    label_encoders[col] = le
print(f"\nEncoded columns: {[c+'_Enc' for c in categorical_features]}")

# 2d – Target Encoding
target_le = LabelEncoder()
df["Performance_Rating_Enc"] = target_le.fit_transform(df["Performance_Rating"])
label_encoders["Performance_Rating"] = target_le
print(f"Target classes: {list(target_le.classes_)} → {list(target_le.transform(target_le.classes_))}")

# Save encoders
os.makedirs("models", exist_ok=True)
joblib.dump(label_encoders, "models/label_encoders.pkl")

# ═══════════════════════════════════════════════════════════════════
#  MODULE 3: EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODULE 3: EXPLORATORY DATA ANALYSIS")
print("="*60)

os.makedirs("static/plots", exist_ok=True)

# 3a – Target Distribution
fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(data=df, x="Performance_Rating", palette="Set2", ax=ax,
              order=["Low", "Medium", "High"])
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x()+p.get_width()/2, p.get_height()+5),
                ha="center", fontsize=12)
ax.set_title("Performance Rating Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("static/plots/target_distribution.png", dpi=120)
plt.close()

# 3b – Department-wise Performance
fig, ax = plt.subplots(figsize=(10, 5))
dept_perf = df.groupby(["Department", "Performance_Rating"]).size().unstack().reindex(
    columns=["Low", "Medium", "High"])
dept_perf.plot(kind="bar", ax=ax, colormap="Set2")
ax.set_title("Department-wise Performance Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("static/plots/department_performance.png", dpi=120)
plt.close()

# 3c – Correlation Heatmap
numeric_df = df.select_dtypes(include=[np.number])
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, linewidths=0.5, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/correlation_heatmap.png", dpi=120)
plt.close()

# 3d – Job Satisfaction vs Performance
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="Performance_Rating", y="Job_Satisfaction_Score",
            palette="Set2", ax=ax, order=["Low", "Medium", "High"])
ax.set_title("Job Satisfaction Score by Performance Rating", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/satisfaction_vs_performance.png", dpi=120)
plt.close()

# 3e – Age Distribution
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(data=df, x="Age", hue="Performance_Rating", kde=True,
             palette="Set2", ax=ax, hue_order=["Low", "Medium", "High"])
ax.set_title("Age Distribution by Performance Rating", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/age_distribution.png", dpi=120)
plt.close()

# 3f – Salary vs Performance
fig, ax = plt.subplots(figsize=(8, 5))
sns.violinplot(data=df, x="Performance_Rating", y="Salary",
               palette="Set2", ax=ax, order=["Low", "Medium", "High"])
ax.set_title("Salary Distribution by Performance Rating", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/salary_vs_performance.png", dpi=120)
plt.close()

print("EDA plots saved to static/plots/")

# ═══════════════════════════════════════════════════════════════════
#  MODULE 4: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODULE 4: FEATURE ENGINEERING")
print("="*60)

# 4a – Create new features
df["Experience_per_Age"] = df["Years_of_Experience"] / df["Age"]
df["Satisfaction_Balance_Index"] = (df["Job_Satisfaction_Score"] + df["Work_Life_Balance_Score"]) / 2
df["Project_per_Experience"] = np.where(
    df["Years_of_Experience"] > 0,
    df["Number_of_Projects"] / df["Years_of_Experience"], 0)
df["Training_Effort"] = df["Training_Hours"] * df["Number_of_Projects"]
df["Attendance_Satisfaction"] = df["Attendance_Percentage"] * df["Job_Satisfaction_Score"] / 100
print(f"New features created: Experience_per_Age, Satisfaction_Balance_Index, "
      f"Project_per_Experience, Training_Effort, Attendance_Satisfaction")

# 4b – Select features
feature_columns = [
    "Age", "Gender_Enc", "Department_Enc", "Job_Role_Enc", "Education_Level_Enc",
    "Years_of_Experience", "Salary", "Training_Hours", "Number_of_Projects",
    "Attendance_Percentage", "Overtime_Hours", "Job_Satisfaction_Score",
    "Work_Life_Balance_Score", "Previous_Performance_Rating_Enc",
    "Experience_per_Age", "Satisfaction_Balance_Index",
    "Project_per_Experience", "Training_Effort", "Attendance_Satisfaction"
]
target_column = "Performance_Rating_Enc"

X = df[feature_columns]
y = df[target_column]

# 4c – Feature Importance via Random Forest (quick)
rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
rf_temp.fit(X, y)
importances = pd.Series(rf_temp.feature_importances_, index=feature_columns).sort_values(ascending=False)
print(f"\nTop 10 Feature Importances:")
for i, (feat, imp) in enumerate(importances.head(10).items()):
    print(f"  {i+1}. {feat}: {imp:.4f}")

# Plot feature importance
fig, ax = plt.subplots(figsize=(10, 6))
importances.head(15).plot(kind="barh", ax=ax, color="teal")
ax.set_title("Top 15 Feature Importances (Random Forest)", fontsize=14, fontweight="bold")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("static/plots/feature_importance.png", dpi=120)
plt.close()

# 4d – Scale numerical features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_columns)
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(feature_columns, "models/feature_columns.pkl")
print(f"\nFeatures scaled. Total features: {len(feature_columns)}")

# ═══════════════════════════════════════════════════════════════════
#  MODULE 5: MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODULE 5: MODEL TRAINING")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15),
    "SVM": SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\n── Training {name} ──")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()

    results[name] = {
        "model": model,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "cv_score": cv,
        "y_pred": y_pred,
    }
    print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | "
          f"F1: {f1:.4f} | CV: {cv:.4f}")

    # Save individual model
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe_name}.pkl")

# ═══════════════════════════════════════════════════════════════════
#  MODULE 6: MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MODULE 6: MODEL EVALUATION")
print("="*60)

# 6a – Comparison Table
eval_data = []
for name, res in results.items():
    eval_data.append({
        "Model": name,
        "Accuracy": round(res["accuracy"], 4),
        "Precision": round(res["precision"], 4),
        "Recall": round(res["recall"], 4),
        "F1-Score": round(res["f1_score"], 4),
        "CV Score": round(res["cv_score"], 4),
    })
eval_df = pd.DataFrame(eval_data).sort_values("Accuracy", ascending=False)
print("\nModel Comparison:")
print(eval_df.to_string(index=False))

# 6b – Best Model
best_name = eval_df.iloc[0]["Model"]
best_model = results[best_name]["model"]
joblib.dump(best_model, "models/best_model.pkl")
print(f"\n★ Best Model: {best_name} (Accuracy: {results[best_name]['accuracy']:.4f})")

# 6c – Confusion Matrices
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()
for idx, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=target_le.classes_, yticklabels=target_le.classes_)
    axes[idx].set_title(f"{name}\nAcc={res['accuracy']:.3f}", fontweight="bold")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")
axes[-1].axis("off")
plt.suptitle("Confusion Matrices – All Models", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/confusion_matrices.png", dpi=120)
plt.close()

# 6d – Model Comparison Bar Chart
fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.arange(len(results))
width = 0.15
metrics = ["accuracy", "precision", "recall", "f1_score", "cv_score"]
colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]
for i, metric in enumerate(metrics):
    vals = [results[n][metric] for n in results]
    ax.bar(x_pos + i * width, vals, width, label=metric.capitalize(), color=colors[i])
ax.set_xticks(x_pos + width * 2)
ax.set_xticklabels(list(results.keys()), rotation=15)
ax.set_ylim(0.5, 1.05)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/plots/model_comparison.png", dpi=120)
plt.close()

# 6e – Best Model Classification Report
print(f"\nClassification Report – {best_name}:")
print(classification_report(y_test, results[best_name]["y_pred"], target_names=target_le.classes_))

# Save evaluation results as JSON
eval_json = {row["Model"]: {k: v for k, v in row.items() if k != "Model"} for _, row in eval_df.iterrows()}
with open("models/evaluation_results.json", "w") as f:
    json.dump(eval_json, f, indent=2)

print("\n✅ All models trained and saved. Plots generated in static/plots/")
