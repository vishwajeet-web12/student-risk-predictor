# 🎓 Student Performance & Dropout Risk Predictor

An explainable machine learning system that predicts a student's academic risk category (**Dropout / Enrolled / Graduate**) and explains *why*, using SHAP-based interpretability. Built as a third-year ML class project.

🔗 **Live Demo:** [student-risk-predictor.streamlit.app](https://student-risk-predictor-z5uk94jappqwdqmwjteuc2z.streamlit.app/)

## Problem Statement

Universities typically identify at-risk students only after grades are released or probation begins, when intervention is far less effective. This project predicts risk early using academic, financial, and demographic data, and explains each prediction so advisors know exactly what to act on, not just a black-box score.

## Features

- 🔍 **Single Student Prediction**: enter a student's details and get an instant risk prediction with a live SHAP explanation
- 📁 **Batch Upload**: upload a CSV of an entire cohort and get predictions for all students at once, filterable and downloadable
- 📊 **Model Insights**: view accuracy, F1-score, confusion matrix, and global SHAP feature importance

## Dataset

[UCI "Predict Students' Dropout and Academic Success"](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success): 4,424 records, 35 features (academic, demographic, socio-economic).

## Tech Stack

- **Data & Modeling:** pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE)
- **Explainability:** SHAP
- **Dashboard:** Streamlit (deployed on Streamlit Community Cloud)
- **Language:** Python 3.13

## Project Structure

```
student-risk-predictor/
├── app/
│   └── dashboard.py        # Streamlit app
├── data/                   # Raw and processed data
├── models/                 # Saved model and label encoder
├── notebooks/
│   └── 01_eda.ipynb        # Exploratory data analysis
├── reports/
│   ├── figures/            # SHAP and EDA plots
│   └── metrics.json        # Model evaluation results
├── src/
│   ├── train.py            # Preprocessing and model training
│   └── explain.py          # SHAP analysis and plots
├── requirements.txt
└── README.md
```

## Results

| Model | Accuracy | Macro F1-Score |
|---|---|---|
| Logistic Regression | 0.73 | 0.693 |
| **Random Forest (selected)** | **0.76** | **0.709** |
| XGBoost | 0.76 | 0.702 |

**Top predictive features (via SHAP):** curricular units approved (1st and 2nd semester), semester grades, tuition fee status, scholarship status.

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

## Limitations

- Trained on data from a single Portuguese institution, so results may not generalize to other universities.
- Predictions are decision support for advisors, not a replacement for human judgment.

## Author

**Vishwajeet**, B.Tech CSE (Third Year)
