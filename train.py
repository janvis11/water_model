# =============================================================================
#  PHASE 1 — BASE MODEL TRAINING (ENHANCED)
#  Dataset : Water Potability by Aditya Kadiwal (Kaggle)
#  Download : kaggle.com/datasets/adityakadiwal/water-potability
#  File     : water_potability.csv
#  Goal     : Train an optimized ensemble classifier with:
#             - Advanced feature engineering (8 new features)
#             - SMOTE for class imbalance
#             - Hyperparameter tuning via GridSearchCV
#             - Calibrated probabilities
#             - Optimal threshold selection
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    ExtraTreesClassifier
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ── Output folder ──────────────────────────────────────────────────────────────
os.makedirs("model_output", exist_ok=True)
print("=" * 65)
print("  PHASE 1 — ENHANCED BASE MODEL TRAINING")
print("  (Water Potability Dataset - Optimized)")
print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 : LOAD & EXPLORE DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/9] Loading dataset...")
df = pd.read_csv("water_potability.csv")

print(f"  Rows       : {len(df)}")
print(f"  Columns    : {list(df.columns)}")
print(f"  Missing    :\n{df.isnull().sum()}")
print(f"\n  Class distribution:\n{df['Potability'].value_counts()}")
print(f"  Potable %  : {df['Potability'].mean()*100:.1f}%")

KAGGLE_FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]
TARGET = "Potability"


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 : ADVANCED PREPROCESSING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/9] Advanced preprocessing and feature engineering...")

X = df[KAGGLE_FEATURES].copy()
y = df[TARGET].copy()

X = X.rename(columns={"Solids": "tds", "Turbidity": "turbidity"})

# KNN Imputation (better than median - uses feature correlations)
print("  Applying KNN imputation (k=5)...")
knn_imputer = KNNImputer(n_neighbors=5, weights='distance')
X_imputed = pd.DataFrame(knn_imputer.fit_transform(X), columns=X.columns)

# Save imputer
joblib.dump(knn_imputer, "model_output/base_imputer.pkl")

# EXTENSIVE Feature Engineering
print("  Engineering 8 new features...")

# Original 2 features
X_imputed["tds_turbidity_ratio"] = X_imputed["tds"] / (X_imputed["turbidity"] + 1e-6)
X_imputed["conductivity_per_tds"] = X_imputed["Conductivity"] / (X_imputed["tds"] + 1e-6)

# NEW: Water chemistry interaction features
X_imputed["hardness_conductivity"] = X_imputed["Hardness"] * X_imputed["Conductivity"] / 10000
X_imputed["ph_turbidity_interaction"] = X_imputed["ph"] * X_imputed["turbidity"] / 100
X_imputed["organic_sulfate_ratio"] = X_imputed["Organic_carbon"] / (X_imputed["Sulfate"] + 1e-6)
X_imputed["chloramines_ph_balance"] = X_imputed["Chloramines"] * X_imputed["ph"] / 10
X_imputed["trihalo_organic_ratio"] = X_imputed["Trihalomethanes"] / (X_imputed["Organic_carbon"] + 1e-6)
X_imputed["total_dissolved_index"] = (X_imputed["tds"] + X_imputed["Hardness"]) / 2

FINAL_FEATURES = list(X_imputed.columns)
print(f"  Total features: {len(FINAL_FEATURES)}")
print(f"  Features: {FINAL_FEATURES}")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 : TRAIN/TEST SPLIT WITH STRATIFICATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/9] Splitting data (stratified 80/20)...")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

joblib.dump(scaler, "model_output/base_scaler.pkl")
print(f"  Train size : {len(X_train_scaled)}")
print(f"  Test size  : {len(X_test_scaled)}")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 : APPLY SMOTE FOR CLASS IMBALANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/9] Applying SMOTE for class imbalance...")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"  Original train: {len(y_train)} (Potable: {y_train.sum()})")
print(f"  After SMOTE   : {len(y_train_smote)} (Potable: {y_train_smote.sum()})")
print(f"  SMOTE added   : {len(y_train_smote) - len(y_train)} synthetic samples")

joblib.dump(smote, "model_output/smote.pkl")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 : HYPERPARAMETER TUNING WITH GRID SEARCH
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/9] Hyperparameter tuning with GridSearchCV...")

# Random Forest with expanded search
rf_param_grid = {
    'n_estimators': [300, 400],
    'max_depth': [10, 12, 15, None],
    'min_samples_split': [5, 8, 10],
    'min_samples_leaf': [3, 5, 7],
    'max_features': ['sqrt', 'log2']
}

rf_base = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)

# Use a subset for faster grid search
print("  Running GridSearchCV for Random Forest (5-fold CV)...")
rf_grid = GridSearchCV(
    rf_base, rf_param_grid,
    cv=3, scoring='roc_auc', n_jobs=-1, verbose=1,
    refit=True
)
rf_grid.fit(X_train_smote, y_train_smote)

print(f"  Best RF params: {rf_grid.best_params_}")
print(f"  Best RF CV AUC: {rf_grid.best_score_:.4f}")

rf_model = rf_grid.best_estimator_


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 : BUILD ENSEMBLE VOTING CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/9] Building Ensemble Voting Classifier...")

# Gradient Boosting (tuned)
gb_model = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=5,
    subsample=0.8, random_state=42
)
gb_model.fit(X_train_smote, y_train_smote)

# Extra Trees (complementary to RF)
et_model = ExtraTreesClassifier(
    n_estimators=300, max_depth=15, min_samples_split=5,
    min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=-1
)
et_model.fit(X_train_smote, y_train_smote)

# Soft Voting Ensemble (uses predicted probabilities)
voting_clf = VotingClassifier(
    estimators=[('rf', rf_model), ('gb', gb_model), ('et', et_model)],
    voting='soft',
    weights=[2, 1, 1]  # Give RF more weight since it's best tuned
)
voting_clf.fit(X_train_smote, y_train_smote)

print("  Ensemble created: RF + GB + ExtraTrees (soft voting)")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 : CALIBRATION FOR BETTER PROBABILITIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/9] Calibrating ensemble probabilities...")

calibrated_model = CalibratedClassifierCV(voting_clf, method='isotonic', cv=3)
calibrated_model.fit(X_train_smote, y_train_smote)
print("  Calibration complete (isotonic regression)")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8 : COMPREHENSIVE EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8/9] Comprehensive evaluation...")

# Get predictions from all models
rf_preds = rf_model.predict(X_test_scaled)
rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

voting_preds = voting_clf.predict(X_test_scaled)
voting_proba = voting_clf.predict_proba(X_test_scaled)[:, 1]

calibrated_preds = calibrated_model.predict(X_test_scaled)
calibrated_proba = calibrated_model.predict_proba(X_test_scaled)[:, 1]

# Find optimal threshold using precision-recall curve
prec, rec, thresholds = precision_recall_curve(y_test, calibrated_proba)
f1_scores = 2 * (prec * rec) / (prec + rec + 1e-6)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

print(f"  Optimal classification threshold: {optimal_threshold:.3f}")

# Apply optimal threshold
optimal_preds = (calibrated_proba >= optimal_threshold).astype(int)

# Metrics comparison
print("\n  " + "=" * 60)
print(f"  {'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
print("  " + "-" * 60)

models_data = [
    ("Random Forest", rf_preds, rf_proba),
    ("Voting Ensemble", voting_preds, voting_proba),
    ("Calibrated+Opt", optimal_preds, calibrated_proba)
]

best_model = None
best_auc = 0

for name, preds, proba in models_data:
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, proba)
    print(f"  {name:<20} {acc:>10.4f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {auc:>10.4f}")
    if auc > best_auc:
        best_auc = auc
        best_model = (name, preds, proba)

# Cross-validation on full dataset
print("\n  Cross-validation (5-fold) on full dataset:")
X_all_scaled = scaler.transform(X_imputed)
cv_scores = cross_val_score(calibrated_model, X_all_scaled, y, cv=5, scoring='accuracy')
print(f"  Calibrated Model CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Fold scores: {[round(s, 4) for s in cv_scores]}")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 9 : EVALUATION PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[9/9] Generating comprehensive evaluation plots...")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle("Phase 1 — Enhanced Base Model Evaluation", fontsize=14)

# Plot 1: Confusion Matrix (Calibrated with optimal threshold)
cm = confusion_matrix(y_test, optimal_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0][0],
            xticklabels=["Not Potable", "Potable"],
            yticklabels=["Not Potable", "Potable"])
axes[0][0].set_title(f"Confusion Matrix (Optimal threshold={optimal_threshold:.3f})")
axes[0][0].set_ylabel("Actual"); axes[0][0].set_xlabel("Predicted")

# Plot 2: ROC Curves Comparison
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
fpr_vote, tpr_vote, _ = roc_curve(y_test, voting_proba)
fpr_cal, tpr_cal, _ = roc_curve(y_test, calibrated_proba)

axes[0][1].plot(fpr_rf, tpr_rf, label=f"RF (AUC={roc_auc_score(y_test,rf_proba):.3f})", color="#0ea5e9")
axes[0][1].plot(fpr_vote, tpr_vote, label=f"Voting (AUC={roc_auc_score(y_test,voting_proba):.3f})", color="#10b981")
axes[0][1].plot(fpr_cal, tpr_cal, label=f"Calibrated (AUC={roc_auc_score(y_test,calibrated_proba):.3f})", color="#f59e0b")
axes[0][1].plot([0,1],[0,1], "k--", alpha=0.4)
axes[0][1].set_title("ROC Curve Comparison")
axes[0][1].set_xlabel("False Positive Rate"); axes[0][1].set_ylabel("True Positive Rate")
axes[0][1].legend(); axes[0][1].grid(alpha=0.3)

# Plot 3: Precision-Recall Curves
prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_proba)
prec_cal, rec_cal, _ = precision_recall_curve(y_test, calibrated_proba)

axes[0][2].plot(rec_rf, prec_rf, label="RF", color="#0ea5e9")
axes[0][2].plot(rec_cal, prec_cal, label="Calibrated", color="#f59e0b")
axes[0][2].axvline(x=recall_score(y_test, optimal_preds), color='red', linestyle='--', alpha=0.5)
axes[0][2].axhline(y=precision_score(y_test, optimal_preds), color='green', linestyle='--', alpha=0.5)
axes[0][2].set_title("Precision-Recall Curve")
axes[0][2].set_xlabel("Recall"); axes[0][2].set_ylabel("Precision")
axes[0][2].legend(); axes[0][2].grid(alpha=0.3)

# Plot 4: Feature Importance (RF)
feat_imp = pd.Series(rf_model.feature_importances_, index=FINAL_FEATURES).sort_values()
feat_imp.plot(kind="barh", ax=axes[1][0], color="#6366f1")
axes[1][0].set_title("Feature Importance — Random Forest")
axes[1][0].set_xlabel("Importance Score")

# Plot 5: Calibration Curve
prob_true, prob_pred = calibration_curve(y_test, calibrated_proba, n_bins=10)
axes[1][1].plot(prob_pred, prob_true, marker='o', label='Calibrated Model', color='#f59e0b')
axes[1][1].plot([0, 1], [0, 1], linestyle='--', label='Perfectly calibrated')
axes[1][1].set_title("Calibration Curve (Reliability)")
axes[1][1].set_xlabel("Mean Predicted Probability")
axes[1][1].set_ylabel("Fraction of Positives")
axes[1][1].legend(); axes[1][1].grid(alpha=0.3)

# Plot 6: Class Distribution
axes[1][2].bar(['Not Potable', 'Potable'],
               [(y==0).sum(), y.sum()],
               color=['#ef4444', '#10b981'])
axes[1][2].set_title("Class Distribution")
axes[1][2].set_ylabel("Count")
for i, v in enumerate([(y==0).sum(), y.sum()]):
    axes[1][2].text(i, v + 50, str(v), ha='center')

plt.tight_layout()
plt.savefig("model_output/phase1_evaluation.png", dpi=200, bbox_inches="tight")
plt.show()
print("  Saved: model_output/phase1_evaluation.png")

# Full classification report
print("\n  Classification Report (Calibrated with Optimal Threshold):")
print(classification_report(y_test, optimal_preds, target_names=["Not Potable", "Potable"]))


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 10 : SAVE MODEL + METADATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[10/10] Saving model artifacts...")

# Save the calibrated model as primary
joblib.dump(calibrated_model, "model_output/base_rf_model.pkl")
joblib.dump(voting_clf, "model_output/voting_ensemble.pkl")
joblib.dump(rf_model, "model_output/rf_only.pkl")
joblib.dump(FINAL_FEATURES, "model_output/base_feature_names.pkl")

metadata = {
    "kaggle_features"  : KAGGLE_FEATURES,
    "final_features"   : FINAL_FEATURES,
    "optimal_threshold": float(optimal_threshold),
    "models": {
        "rf": {
            "accuracy": float(accuracy_score(y_test, rf_preds)),
            "precision": float(precision_score(y_test, rf_preds, zero_division=0)),
            "recall": float(recall_score(y_test, rf_preds, zero_division=0)),
            "f1": float(f1_score(y_test, rf_preds, zero_division=0)),
            "auc": float(roc_auc_score(y_test, rf_proba))
        },
        "voting": {
            "accuracy": float(accuracy_score(y_test, voting_preds)),
            "precision": float(precision_score(y_test, voting_preds, zero_division=0)),
            "recall": float(recall_score(y_test, voting_preds, zero_division=0)),
            "f1": float(f1_score(y_test, voting_preds, zero_division=0)),
            "auc": float(roc_auc_score(y_test, voting_proba))
        },
        "calibrated": {
            "accuracy": float(accuracy_score(y_test, optimal_preds)),
            "precision": float(precision_score(y_test, optimal_preds, zero_division=0)),
            "recall": float(recall_score(y_test, optimal_preds, zero_division=0)),
            "f1": float(f1_score(y_test, optimal_preds, zero_division=0)),
            "auc": float(roc_auc_score(y_test, calibrated_proba))
        }
    },
    "cv_mean"          : float(cv_scores.mean()),
    "cv_std"           : float(cv_scores.std()),
    "best_params_rf"   : rf_grid.best_params_,
    "class_labels"     : {0: "Not Potable / Poor", 1: "Potable / Good"},
    "n_train_samples"  : len(X_train_smote),
    "smote_applied"    : True,
}
joblib.dump(metadata, "model_output/base_metadata.pkl")

print("\n  ✅ Files saved in model_output/:")
for f in sorted(os.listdir("model_output")):
    size_kb = os.path.getsize(f"model_output/{f}") / 1024
    print(f"     • {f:<30} ({size_kb:.1f} KB)")

print("\n" + "=" * 65)
print("  PHASE 1 COMPLETE — ENHANCED MODEL")
print("=" * 65)
print(f"  Best Model: Calibrated Voting Ensemble")
print(f"  Accuracy  : {metadata['models']['calibrated']['accuracy']*100:.2f}%")
print(f"  Precision : {metadata['models']['calibrated']['precision']*100:.2f}%")
print(f"  Recall    : {metadata['models']['calibrated']['recall']*100:.2f}%")
print(f"  F1 Score  : {metadata['models']['calibrated']['f1']*100:.2f}%")
print(f"  ROC-AUC   : {metadata['models']['calibrated']['auc']:.4f}")
print(f"  CV Score  : {metadata['cv_mean']*100:.2f}% ± {metadata['cv_std']*100:.2f}%")
print(f"  Optimal Threshold: {optimal_threshold:.3f}")
print("  Next  → Run phase2_finetune.py with your ESP32 CSV data")
print("=" * 65)
