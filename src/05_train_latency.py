import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier, plot_importance
import seaborn as sns
import joblib
import json

# ---------------- CONFIG ----------------
DATA_DIR = "preprocessed_data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- LOAD ----------------
X = np.load(os.path.join(DATA_DIR, "latency_features.npy"))
y = np.load(os.path.join(DATA_DIR, "latency_targets.npy"))
print(f"Loaded latency data - X: {X.shape}, y: {y.shape}")

# ---------------- CLEAN ----------------
X = np.nan_to_num(X)
y = np.nan_to_num(y)

# ---------------- TRIM OUTLIERS ----------------
cutoff = np.percentile(y, 99)
mask = y <= cutoff
X, y = X[mask], y[mask]
print(f"Trimmed to {len(y)} samples (removed {100 - (len(y)/43530*100):.2f}% outliers)")
print(f"Latency range after trim: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}")

# ---------------- SCALE FEATURES ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- CLASS LABEL CREATION (AND SAVE THRESHOLDS) ----------------
def label_latency_percentile(y):
    p30, p70 = np.percentile(y, [30, 70])
    labels = np.zeros_like(y, dtype=int)
    labels[y >= p30] = 1
    labels[y >= p70] = 2
    return labels, (p30, p70)

y_class, thresholds = label_latency_percentile(y)
print(f"Class distribution: {np.bincount(y_class)}")
print(f"Latency thresholds saved: 30th={thresholds[0]:.2f}, 70th={thresholds[1]:.2f}")

# Save thresholds for future inference consistency
with open(os.path.join(MODEL_DIR, "latency_class_thresholds.json"), "w") as f:
    json.dump({"p30": thresholds[0], "p70": thresholds[1]}, f, indent=4)

# ---------------- SPLIT DATA ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# ---------------- TRAIN XGBOOST CLASSIFIER ----------------
model = XGBClassifier(
    n_estimators=800,
    learning_rate=0.03,
    max_depth=10,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.3,
    reg_lambda=2.5,
    reg_alpha=1.2,
    objective="multi:softprob",
    random_state=42,
    n_jobs=-1
)

print("\nTraining XGBoost Classifier on enhanced latency features...")
model.fit(X_train, y_train)
print("Training complete.\n")

# ---------------- EVALUATE ----------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("===== XGBOOST LATENCY CLASSIFICATION METRICS =====")
print(f"Accuracy: {acc*100:.2f}%\n")
print("Classification Report:")
print(classification_report(
    y_test, y_pred, target_names=["Low (<30%)", "Medium (30-70%)", "High (>70%)"]
))
print("===========================================================\n")

# ---------------- SAVE MODEL + SCALER ----------------
model_path = os.path.join(MODEL_DIR, "latency_xgb_classifier.pkl")
scaler_path = os.path.join(MODEL_DIR, "latency_scaler.pkl")
joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)
print(f"Model saved to: {model_path}")
print(f"Scaler saved to: {scaler_path}")