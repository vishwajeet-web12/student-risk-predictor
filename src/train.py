import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

# load processed data
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

print("Data loaded:", X_train.shape, X_test.shape)

# scale features for logistic regression only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}

# ---------- Logistic Regression ----------
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)
print(classification_report(y_test, lr_preds))
results['logistic_regression'] = f1_score(y_test, lr_preds, average='macro')

# ---------- Random Forest ----------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
print(classification_report(y_test, rf_preds))
results['random_forest'] = f1_score(y_test, rf_preds, average='macro')

# ---------- XGBoost ----------
print("\nTraining XGBoost...")
xgb = XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)
print(classification_report(y_test, xgb_preds))
results['xgboost'] = f1_score(y_test, xgb_preds, average='macro')

# ---------- Compare and pick best ----------
print("\n=== Model Comparison (Macro F1) ===")
for name, score in results.items():
    print(f"{name}: {score:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nBest model: {best_model_name}")

best_models = {'logistic_regression': lr, 'random_forest': rf, 'xgboost': xgb}
best_model = best_models[best_model_name]

# save best model + scaler
joblib.dump(best_model, 'models/model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(best_model_name, 'models/model_name.pkl')

print("\nBest model saved to models/model.pkl")

import json
from sklearn.metrics import confusion_matrix, accuracy_score

# ---------- Save detailed metrics ----------
best_preds = best_model.predict(X_test if best_model_name != 'logistic_regression' else X_test_scaled)

metrics = {
    'best_model': best_model_name,
    'accuracy': round(accuracy_score(y_test, best_preds), 4),
    'macro_f1': round(results[best_model_name], 4),
    'all_model_scores': {k: round(v, 4) for k, v in results.items()},
    'confusion_matrix': confusion_matrix(y_test, best_preds).tolist(),
    'class_labels': ['Dropout', 'Enrolled', 'Graduate']
}

with open('reports/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

print("\nMetrics saved to reports/metrics.json")