"""
Employee Performance Analytics – Flask Web Application
Modules 7: Prediction System + Dashboard
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import json
import os

app = Flask(__name__)

# ── Load Models & Preprocessors ─────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
label_encoders = joblib.load(os.path.join(BASE, "models", "label_encoders.pkl"))
scaler = joblib.load(os.path.join(BASE, "models", "scaler.pkl"))
feature_columns = joblib.load(os.path.join(BASE, "models", "feature_columns.pkl"))
best_model = joblib.load(os.path.join(BASE, "models", "best_model.pkl"))
target_le = label_encoders["Performance_Rating"]

with open(os.path.join(BASE, "models", "evaluation_results.json")) as f:
    eval_results = json.load(f)

# Model names for comparison page
model_files = {
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "SVM": "svm.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
}


# ── Routes ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form

        # Parse inputs
        age = int(data.get("age"))
        gender = data.get("gender")
        department = data.get("department")
        job_role = data.get("job_role")
        education_level = data.get("education_level")
        years_experience = int(data.get("years_experience"))
        salary = int(data.get("salary"))
        training_hours = int(data.get("training_hours"))
        num_projects = int(data.get("num_projects"))
        attendance = float(data.get("attendance"))
        overtime = int(data.get("overtime"))
        job_satisfaction = int(data.get("job_satisfaction"))
        work_life_balance = int(data.get("work_life_balance"))
        prev_rating = data.get("prev_rating")

        # Encode categoricals
        gender_enc = label_encoders["Gender"].transform([gender])[0]
        dept_enc = label_encoders["Department"].transform([department])[0]
        role_enc = label_encoders["Job_Role"].transform([job_role])[0]
        edu_enc = label_encoders["Education_Level"].transform([education_level])[0]
        prev_enc = label_encoders["Previous_Performance_Rating"].transform([prev_rating])[0]

        # Feature engineering
        exp_per_age = years_experience / age if age > 0 else 0
        satisfaction_balance = (job_satisfaction + work_life_balance) / 2
        proj_per_exp = num_projects / years_experience if years_experience > 0 else 0
        training_effort = training_hours * num_projects
        attendance_satisfaction = attendance * job_satisfaction / 100

        # Build feature vector
        features = [
            age, gender_enc, dept_enc, role_enc, edu_enc,
            years_experience, salary, training_hours, num_projects,
            attendance, overtime, job_satisfaction,
            work_life_balance, prev_enc,
            exp_per_age, satisfaction_balance,
            proj_per_exp, training_effort, attendance_satisfaction
        ]

        feature_df = pd.DataFrame([features], columns=feature_columns)
        feature_scaled_df = pd.DataFrame(scaler.transform(feature_df), columns=feature_columns)

        # Predict
        prediction = best_model.predict(feature_scaled_df)[0]
        probabilities = best_model.predict_proba(feature_scaled_df)[0]

        rating = target_le.inverse_transform([prediction])[0]
        confidence = round(max(probabilities) * 100, 2)

        # Stars mapping
        stars = {"Low": "⭐", "Medium": "⭐⭐", "High": "⭐⭐⭐"}
        colors = {"Low": "#e74c3c", "Medium": "#f39c12", "High": "#27ae60"}

        # Individual class probabilities
        class_probs = {}
        for i, cls in enumerate(target_le.classes_):
            class_probs[cls] = round(probabilities[i] * 100, 2)

        result = {
            "rating": rating,
            "stars": stars.get(rating, ""),
            "confidence": confidence,
            "color": colors.get(rating, "#333"),
            "class_probabilities": class_probs,
        }

        return render_template("result.html", result=result, input_data=data.to_dict())

    except Exception as e:
        return render_template("result.html", error=str(e))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint for predictions."""
    try:
        data = request.json
        # Same logic as above but returns JSON
        age = int(data.get("age"))
        gender = data.get("gender")
        department = data.get("department")
        job_role = data.get("job_role")
        education_level = data.get("education_level")
        years_experience = int(data.get("years_experience"))
        salary = int(data.get("salary"))
        training_hours = int(data.get("training_hours"))
        num_projects = int(data.get("num_projects"))
        attendance = float(data.get("attendance"))
        overtime = int(data.get("overtime"))
        job_satisfaction = int(data.get("job_satisfaction"))
        work_life_balance = int(data.get("work_life_balance"))
        prev_rating = data.get("prev_rating")

        gender_enc = label_encoders["Gender"].transform([gender])[0]
        dept_enc = label_encoders["Department"].transform([department])[0]
        role_enc = label_encoders["Job_Role"].transform([job_role])[0]
        edu_enc = label_encoders["Education_Level"].transform([education_level])[0]
        prev_enc = label_encoders["Previous_Performance_Rating"].transform([prev_rating])[0]

        exp_per_age = years_experience / age if age > 0 else 0
        satisfaction_balance = (job_satisfaction + work_life_balance) / 2
        proj_per_exp = num_projects / years_experience if years_experience > 0 else 0
        training_effort = training_hours * num_projects
        attendance_satisfaction = attendance * job_satisfaction / 100

        features = [
            age, gender_enc, dept_enc, role_enc, edu_enc,
            years_experience, salary, training_hours, num_projects,
            attendance, overtime, job_satisfaction,
            work_life_balance, prev_enc,
            exp_per_age, satisfaction_balance,
            proj_per_exp, training_effort, attendance_satisfaction
        ]

        feature_df = pd.DataFrame([features], columns=feature_columns)
        feature_scaled_df = pd.DataFrame(scaler.transform(feature_df), columns=feature_columns)

        prediction = best_model.predict(feature_scaled_df)[0]
        probabilities = best_model.predict_proba(feature_scaled_df)[0]
        rating = target_le.inverse_transform([prediction])[0]
        confidence = round(max(probabilities) * 100, 2)

        class_probs = {}
        for i, cls in enumerate(target_le.classes_):
            class_probs[cls] = round(probabilities[i] * 100, 2)

        return jsonify({
            "success": True,
            "prediction": rating,
            "confidence": confidence,
            "class_probabilities": class_probs
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", eval_results=eval_results,
                           best_model=list(eval_results.keys())[0])


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
