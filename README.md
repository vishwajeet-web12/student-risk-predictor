# 🎓 Student Performance & Dropout Risk Predictor

An Explainable Machine Learning system that predicts a student's academic risk category (Dropout / Enrolled / Graduate) and explains *why*, using SHAP-based interpretability — built as a final-year ML class project.

## Problem Statement

Universities typically identify at-risk students only after grades are released or probation begins — by which point intervention is far less effective. This project predicts risk early using academic, financial, and demographic data, and explains each prediction so advisors know exactly what to act on — not just a black-box score.

## Features

- 🔍 **Single Student Prediction** — enter a student's details, get an instant risk prediction with a live SHAP explanation
- 📁 **Batch Upload** — upload a CSV of an entire class/cohort, get risk predictions for all students at once, filterable and downloadable
- 📊 **Model Insights** — view model accuracy, F1-score, confusion matrix, and global SHAP feature importance

## Dataset

[UCI "Predict Students' Dropout and Academic Success"](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) — 4,424 records, 35 features (academic, demographic, socio-economic).

## Tech Stack

- **Data & Modeling:** pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE)
- **Explainability:** SHAP
- **Dashboard:** Streamlit
- **Language:** Python 3.13

## Project Structure


## Results

| Model | Accuracy | Macro F1-Score |
|---|---|---|
| Logistic Regression | 0.73 | 0.693 |
| **Random Forest (selected)** | **0.76** | **0.709** |
| XGBoost | 0.76 | 0.702 |

**Top predictive features (via SHAP):** Curricular units approved (1st & 2nd semester), semester grades, tuition fee status, scholarship status.

## How to Run Locally

1. Clone the repository
```bash
   git clone <your-repo-url>
   cd student-risk-predictor
```

2. Create and activate a virtual environment
```bash
   python -m venv venv
   venv\Scripts\Activate.ps1        # Windows
   source venv/bin/activate         # Mac/Linux
```

3. Install dependencies
```bash
   pip install -r requirements.txt
```

4. Run preprocessing and training (if models aren't already saved)
```bash
   python src/train.py
   python src/explain.py
```

5. Launch the dashboard
```bash
   streamlit run app/dashboard.py
```

## Author

Vishwajeet — B.Tech CSE, Third Year