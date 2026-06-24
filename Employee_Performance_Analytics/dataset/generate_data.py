"""
Module 1: Data Collection
Generates synthetic employee performance data and stores in CSV format.
"""

import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

N = 2000  # Number of employee records

# ── Feature Generation ──────────────────────────────────────────────

employee_ids = [f"EMP{str(i+1).zfill(4)}" for i in range(N)]
ages = np.random.randint(22, 60, N)
genders = np.random.choice(["Male", "Female", "Non-Binary"], N, p=[0.48, 0.48, 0.04])
departments = np.random.choice(
    ["Sales", "Engineering", "HR", "Marketing", "Finance", "Operations"], N
)
job_roles = np.random.choice(
    ["Junior", "Mid-Level", "Senior", "Lead", "Manager", "Director"], N,
    p=[0.25, 0.30, 0.20, 0.10, 0.10, 0.05]
)
education_levels = np.random.choice(
    ["High School", "Bachelor", "Master", "PhD"], N, p=[0.15, 0.40, 0.35, 0.10]
)
years_experience = np.clip(
    (ages - 22) + np.random.normal(0, 2, N), 0, 40
).astype(int)

# Salary depends on experience, department, and role
base_salary = 30000 + years_experience * 2500
dept_bonus = {
    "Sales": 0.90, "Engineering": 1.25, "HR": 0.95,
    "Marketing": 1.00, "Finance": 1.15, "Operations": 0.95
}
role_bonus = {
    "Junior": 0.70, "Mid-Level": 1.00, "Senior": 1.30,
    "Lead": 1.55, "Manager": 1.80, "Director": 2.20
}
salary = np.array([
    int(base_salary[i] * dept_bonus[departments[i]] * role_bonus[job_roles[i]]
        + np.random.normal(0, 5000))
    for i in range(N)
])
salary = np.clip(salary, 25000, 300000)

training_hours = np.random.randint(5, 120, N)
num_projects = np.random.randint(1, 15, N)
attendance_pct = np.clip(np.random.normal(90, 8, N), 50, 100).round(1)
overtime_hours = np.random.randint(0, 30, N)
job_satisfaction = np.random.randint(1, 11, N)
work_life_balance = np.random.randint(1, 11, N)
prev_rating = np.random.choice(["Low", "Medium", "High"], N, p=[0.20, 0.50, 0.30])

# ── Target: Performance Rating ──────────────────────────────────────
# Build a score that correlates with the target
score = (
    (job_satisfaction / 10) * 0.20 +
    (work_life_balance / 10) * 0.15 +
    (attendance_pct / 100) * 0.15 +
    (training_hours / 120) * 0.10 +
    (num_projects / 15) * 0.10 +
    (1 - overtime_hours / 30) * 0.10 +
    (years_experience / 40) * 0.05 +
    np.where(np.array([prev_rating[i] == "High" for i in range(N)]), 0.10,
             np.where(np.array([prev_rating[i] == "Medium" for i in range(N)]), 0.05, 0.0)) +
    np.random.normal(0, 0.08, N)
)

# Map score to rating
performance_rating = np.where(
    score >= 0.55, "High",
    np.where(score >= 0.35, "Medium", "Low")
)

# ── Inject Missing Values (~3%) ─────────────────────────────────────
df = pd.DataFrame({
    "Employee_ID": employee_ids,
    "Age": ages,
    "Gender": genders,
    "Department": departments,
    "Job_Role": job_roles,
    "Education_Level": education_levels,
    "Years_of_Experience": years_experience,
    "Salary": salary,
    "Training_Hours": training_hours,
    "Number_of_Projects": num_projects,
    "Attendance_Percentage": attendance_pct,
    "Overtime_Hours": overtime_hours,
    "Job_Satisfaction_Score": job_satisfaction,
    "Work_Life_Balance_Score": work_life_balance,
    "Previous_Performance_Rating": prev_rating,
    "Performance_Rating": performance_rating,
})

# Add some missing values
for col in ["Salary", "Training_Hours", "Attendance_Percentage", "Job_Satisfaction_Score"]:
    idx = np.random.choice(N, size=int(N * 0.03), replace=False)
    df.loc[idx, col] = np.nan

# Add a few duplicate rows
dup_idx = np.random.choice(N, size=15, replace=False)
df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

df.to_csv("employee_data.csv", index=False)
print(f"Dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Target distribution:\n{df['Performance_Rating'].value_counts()}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
