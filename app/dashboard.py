import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import json
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Student Risk Predictor", layout="wide")


# ---------- Load model and supporting files ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "models" / "model.pkl")
    le = joblib.load(BASE_DIR / "models" / "label_encoder.pkl")

    # Build the SHAP explainer at runtime instead of loading a pickle
    # (pickled explainers break across shap/python versions)
    tree_model = model.steps[-1][1] if hasattr(model, "steps") else model
    explainer = shap.TreeExplainer(tree_model)

    with open(BASE_DIR / "reports" / "metrics.json") as f:
        metrics = json.load(f)
    return model, explainer, le, metrics


model, explainer, le, metrics = load_artifacts()
class_names = ["Dropout", "Enrolled", "Graduate"]

X_test = pd.read_csv(BASE_DIR / "data" / "processed" / "X_test.csv")

st.title("🎓 Student Performance & Dropout Risk Predictor")
st.caption("Explainable ML system for early identification of at-risk students")

tab1, tab2, tab3 = st.tabs(
    ["🔍 Single Student Prediction", "📁 Batch Upload", "📊 Model Insights"]
)

# ================= TAB 1: SINGLE STUDENT PREDICTION =================
with tab1:
    st.subheader("Enter Student Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        curricular_2nd_approved = st.number_input("2nd Sem Approved Units", 0, 30, 5)
        curricular_1st_approved = st.number_input("1st Sem Approved Units", 0, 30, 5)
        curricular_2nd_grade = st.number_input("2nd Sem Grade", 0.0, 20.0, 12.0)

    with col2:
        curricular_1st_grade = st.number_input("1st Sem Grade", 0.0, 20.0, 12.0)
        tuition_up_to_date = st.selectbox("Tuition Fees Up to Date", ["Yes", "No"])
        scholarship = st.selectbox("Scholarship Holder", ["Yes", "No"])

    with col3:
        age = st.number_input("Age at Enrollment", 17, 70, 20)
        debtor = st.selectbox("Debtor", ["Yes", "No"])
        gender = st.selectbox("Gender", ["Male", "Female"])

    if st.button("Predict Risk", type="primary"):
        input_row = X_test.iloc[0:1].copy()

        input_row["Curricular units 2nd sem (approved)"] = curricular_2nd_approved
        input_row["Curricular units 1st sem (approved)"] = curricular_1st_approved
        input_row["Curricular units 2nd sem (grade)"] = curricular_2nd_grade
        input_row["Curricular units 1st sem (grade)"] = curricular_1st_grade
        input_row["Tuition fees up to date"] = 1 if tuition_up_to_date == "Yes" else 0
        input_row["Scholarship holder"] = 1 if scholarship == "Yes" else 0
        input_row["Age at enrollment"] = age
        input_row["Debtor"] = 1 if debtor == "Yes" else 0
        input_row["Gender"] = 1 if gender == "Male" else 0

        pred_class = int(model.predict(input_row)[0])
        pred_proba = model.predict_proba(input_row)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        risk_col1, risk_col2 = st.columns([1, 2])

        with risk_col1:
            predicted_label = class_names[pred_class]
            if predicted_label == "Dropout":
                st.error(f"⚠️ Predicted: **{predicted_label}**")
            elif predicted_label == "Enrolled":
                st.warning(f"📘 Predicted: **{predicted_label}**")
            else:
                st.success(f"✅ Predicted: **{predicted_label}**")

            st.write("**Confidence:**")
            for i, name in enumerate(class_names):
                st.write(f"{name}: {pred_proba[i]*100:.1f}%")

        with risk_col2:
            st.write("**Why this prediction? (SHAP Explanation)**")
            shap_vals_input = explainer.shap_values(input_row)

            # Newer shap returns an array (samples, features, classes);
            # older versions return a list of arrays, one per class.
            if isinstance(shap_vals_input, list):
                values = shap_vals_input[pred_class][0]
            else:
                values = shap_vals_input[0, :, pred_class]

            shap_explanation = shap.Explanation(
                values=values,
                base_values=explainer.expected_value[pred_class],
                data=input_row.iloc[0],
                feature_names=input_row.columns.tolist(),
            )

            plt.figure()
            shap.plots.waterfall(shap_explanation, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)

# ================= TAB 2: BATCH UPLOAD =================
with tab2:
    st.subheader("Upload a CSV of Multiple Students")
    st.write(
        "Upload a CSV with the same columns as the training data to get "
        "risk predictions for an entire class or cohort."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        try:
            preds = model.predict(batch_df)
            probas = model.predict_proba(batch_df)

            results_df = batch_df.copy()
            results_df["Predicted_Risk"] = [class_names[int(p)] for p in preds]
            results_df["Dropout_Prob"] = probas[:, 0].round(3)
            results_df["Enrolled_Prob"] = probas[:, 1].round(3)
            results_df["Graduate_Prob"] = probas[:, 2].round(3)

            st.success(f"Predictions generated for {len(results_df)} students.")

            risk_filter = st.multiselect(
                "Filter by predicted risk category",
                options=class_names,
                default=class_names,
            )
            filtered_df = results_df[results_df["Predicted_Risk"].isin(risk_filter)]

            st.dataframe(filtered_df, width="stretch")

            csv_download = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Results as CSV",
                csv_download,
                "risk_predictions.csv",
                "text/csv",
            )

        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.write("Make sure your CSV has the same columns as the training data.")

# ================= TAB 3: MODEL INSIGHTS =================
with tab3:
    st.subheader("Model Performance Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Best Model", metrics["best_model"].replace("_", " ").title())
    col2.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    col3.metric("Macro F1-Score", f"{metrics['macro_f1']:.3f}")

    st.markdown("---")

    st.write("**Model Comparison (Macro F1-Score)**")
    comparison_df = pd.DataFrame(
        list(metrics["all_model_scores"].items()),
        columns=["Model", "Macro F1"],
    )
    comparison_df["Model"] = comparison_df["Model"].str.replace("_", " ").str.title()
    st.bar_chart(comparison_df.set_index("Model"))

    st.markdown("---")

    st.write("**Confusion Matrix**")
    cm = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"Actual: {c}" for c in metrics["class_labels"]],
        columns=[f"Predicted: {c}" for c in metrics["class_labels"]],
    )
    st.dataframe(cm, width="stretch")

    st.markdown("---")

    st.write("**Global Feature Importance (SHAP)**")
    st.image(
        str(BASE_DIR / "reports" / "figures" / "shap_summary_bar.png"),
        width="stretch",
    )