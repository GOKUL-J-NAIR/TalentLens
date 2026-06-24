# 📊 Employee Performance Analytics

**Predicting Employee Performance Ratings Using Machine Learning**

---

## 🎯 Problem Statement

Organizations need to evaluate employee performance accurately to make informed decisions regarding promotions, training, rewards, and workforce planning. Traditional performance evaluation methods can be subjective and time-consuming. This project develops a machine learning model that predicts employee performance ratings based on various employee-related factors.

## 📋 Objectives

- Predict employee performance ratings
- Identify key factors affecting employee performance
- Compare multiple machine learning algorithms
- Provide HR departments with data-driven insights
- Improve workforce management and decision-making

## ⚙️ System Workflow

```
Employee Dataset → Data Preprocessing → EDA → Feature Engineering
    → Train-Test Split → Model Training → Model Evaluation
        → Best Model Selection → Prediction Dashboard
```

## 📐 Dataset Features

| Feature                       | Type        | Description                            |
|-------------------------------|-------------|----------------------------------------|
| Employee ID                   | Identifier  | Unique employee identifier             |
| Age                           | Numerical   | Employee age (22–60)                   |
| Gender                        | Categorical | Male / Female / Non-Binary             |
| Department                    | Categorical | Sales, Engineering, HR, Marketing, etc.|
| Job Role                      | Categorical | Junior to Director                     |
| Education Level               | Categorical | High School to PhD                     |
| Years of Experience           | Numerical   | 0–40 years                             |
| Salary                        | Numerical   | Annual salary in USD                   |
| Training Hours                | Numerical   | Training hours completed               |
| Number of Projects            | Numerical   | Active project count                   |
| Attendance Percentage         | Numerical   | 50–100%                                |
| Overtime Hours                | Numerical   | Monthly overtime hours                 |
| Job Satisfaction Score        | Numerical   | 1–10 scale                            |
| Work-Life Balance Score       | Numerical   | 1–10 scale                            |
| Previous Performance Rating   | Categorical | Low / Medium / High                    |
| **Performance Rating**        | **Target**  | **Low / Medium / High**                |

## 🤖 Machine Learning Models

| Model             | Algorithm               |
|-------------------|-------------------------|
| Decision Tree     | Tree-based classifier   |
| Random Forest     | Ensemble (bagging)      |
| SVM               | RBF kernel classifier   |
| Naive Bayes       | Probabilistic (Gaussian)|
| Gradient Boosting | Sequential boosting     |

## 📁 Project Structure

```
Employee_Performance_Analytics/
├── dataset/
│   ├── employee_data.csv        # Synthetic dataset (2000 records)
│   └── generate_data.py         # Data generation script
├── models/
│   ├── best_model.pkl           # Best performing model
│   ├── random_forest.pkl        # Random Forest model
│   ├── decision_tree.pkl        # Decision Tree model
│   ├── svm.pkl                  # SVM model
│   ├── naive_bayes.pkl          # Naive Bayes model
│   ├── gradient_boosting.pkl    # Gradient Boosting model
│   ├── label_encoders.pkl       # Categorical encoders
│   ├── scaler.pkl               # Standard scaler
│   ├── feature_columns.pkl      # Feature list
│   └── evaluation_results.json  # Model metrics
├── static/
│   ├── css/
│   │   └── style.css            # Main stylesheet
│   ├── js/
│   │   └── script.js            # Frontend JavaScript
│   └── plots/                   # EDA & evaluation charts
├── templates/
│   ├── index.html               # Prediction form page
│   ├── result.html              # Prediction result page
│   ├── dashboard.html           # Analytics dashboard
│   └── about.html               # Project info page
├── notebook/
│   └── model_training.ipynb     # Jupyter notebook (optional)
├── app.py                       # Flask web application
├── model_pipeline.py            # ML pipeline (training)
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone or download the project
cd Employee_Performance_Analytics

# Install dependencies
pip install -r requirements.txt
```

### Step 1: Generate Dataset

```bash
cd dataset
python generate_data.py
```

### Step 2: Train Models

```bash
cd ..
python model_pipeline.py
```

### Step 3: Run the Web Application

```bash
python app.py
```

Open your browser and navigate to: **http://localhost:5000**

## 📈 Expected Output

**Input Example:**
- Age = 30
- Experience = 5 years
- Attendance = 95%
- Training Hours = 40
- Job Satisfaction = 8

**Output:**
```
Predicted Performance Rating:
⭐⭐⭐ High Performer

Confidence Score: 92%
```

## 💻 Technology Stack

| Category       | Technology                      |
|----------------|---------------------------------|
| Frontend       | HTML, CSS, JavaScript           |
| Backend        | Python, Flask                   |
| ML             | Scikit-learn                    |
| Data           | Pandas, NumPy                   |
| Visualization  | Matplotlib, Seaborn             |
| Storage        | CSV, Joblib (PKL)               |

## 📊 Evaluation Metrics

- **Accuracy** – Overall prediction correctness
- **Precision** – Positive prediction quality
- **Recall** – True positive detection rate
- **F1-Score** – Harmonic mean of precision & recall
- **Confusion Matrix** – Detailed classification breakdown
- **Cross-Validation** – Robustness assessment

## 📝 License

This project is for educational and research purposes.

---

© 2026 Employee Performance Analytics | Machine Learning Powered
