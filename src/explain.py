import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# load model and data
model = joblib.load('models/model.pkl')
X_test = pd.read_csv('data/processed/X_test.csv')
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

print("Model and data loaded.")
print("Model type:", type(model).__name__)

# ---------- Global Explanation ----------
print("\nGenerating SHAP explainer...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

print("SHAP values shape:", 
      shap_values.shape if hasattr(shap_values, 'shape') else len(shap_values))

# summary plot (bar) - overall feature importance
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type='bar', show=False, 
                   class_names=['Dropout', 'Enrolled', 'Graduate'])
plt.tight_layout()
plt.savefig('reports/figures/shap_summary_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary_bar.png")

# save the explainer and shap values for reuse in dashboard
joblib.dump(explainer, 'models/shap_explainer.pkl')

print("\nExplainability setup complete.")
# ---------- Local Explanation: single student example ----------
sample_idx = 0  # first student in test set, just as an example
sample = X_test.iloc[[sample_idx]]

pred_class = model.predict(sample)[0]
pred_proba = model.predict_proba(sample)[0]
class_names = ['Dropout', 'Enrolled', 'Graduate']

print(f"\n--- Explaining student at index {sample_idx} ---")
print(f"Predicted class: {class_names[pred_class]}")
print(f"Probabilities: Dropout={pred_proba[0]:.2f}, Enrolled={pred_proba[1]:.2f}, Graduate={pred_proba[2]:.2f}")

# waterfall plot for the predicted class
shap_explanation = shap.Explanation(
    values=shap_values[sample_idx, :, pred_class],
    base_values=explainer.expected_value[pred_class],
    data=sample.iloc[0],
    feature_names=X_test.columns.tolist()
)

plt.figure()
shap.plots.waterfall(shap_explanation, show=False)
plt.tight_layout()
plt.savefig('reports/figures/shap_waterfall_sample.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_waterfall_sample.png")