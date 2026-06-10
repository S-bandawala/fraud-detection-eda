"""
=============================================================================
PROJECT 1: CREDIT CARD FRAUD DETECTION
Week 2 — Logistic Regression, AUC-ROC, Feature Selection
=============================================================================

WHAT YOU'LL BUILD TODAY:
  1. Your first fraud detection model (Logistic Regression)
  2. Precision, Recall, F1 — calculated in code
  3. ROC curve plotted from scratch
  4. Feature importance — which V columns matter most
  5. Model A (28 features) vs Model B (12 features) — generalisation gap test

BEFORE RUNNING:
  py -m pip install scikit-learn

RUN:
  py week02_auc_roc.py
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# sklearn = scikit-learn, the standard ML library
# Each import brings in one specific tool
from sklearn.linear_model    import LogisticRegression   # Our model
from sklearn.model_selection import train_test_split     # Split data into train/test
from sklearn.metrics         import (
    precision_score, recall_score, f1_score,             # The metrics we learned
    roc_curve, auc,                                      # For ROC curve
    confusion_matrix, classification_report              # Full summary
)
from sklearn.preprocessing   import StandardScaler       # Normalise features

# ============================================================
# SECTION 1: LOAD DATA
# ============================================================

THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(THIS_DIR, '..', 'data', 'creditcard.csv')
OUT_DIR   = os.path.join(THIS_DIR, '..', 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("=" * 60)
print("DATA LOADED")
print("=" * 60)
print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Fraud: {df.Class.sum()} | Legit: {(df.Class==0).sum()}")

# ============================================================
# SECTION 2: PREPARE FEATURES AND TARGET
# ============================================================

# X = features (everything except Class)
# y = target (what we want to predict — Class 0/1)
# This is standard ML convention — you'll see X, y everywhere
feature_cols = [c for c in df.columns if c != 'Class']
X = df[feature_cols]
y = df['Class']

# TRAIN/TEST SPLIT
# We train on 70% of data, test on the remaining 30%
# The model NEVER sees test data during training
# test_size=0.3 = 30% test
# random_state=42 = reproducible split (same result every run)
# stratify=y = keep same fraud ratio in both train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTrain set: {len(X_train)} rows | Test set: {len(X_test)} rows")
print(f"Train fraud rate: {y_train.mean()*100:.1f}% | Test fraud rate: {y_test.mean()*100:.1f}%")

# FEATURE SCALING
# Logistic Regression is sensitive to feature scale
# StandardScaler converts each feature to mean=0, std=1
# IMPORTANT: fit on train only, transform both train and test
# Fitting on test would be data leakage
scaler  = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # Learn scale from train, apply
X_test_scaled  = scaler.transform(X_test)         # Apply same scale to test

# ============================================================
# SECTION 3: MODEL A — ALL 28 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("MODEL A — ALL 28 FEATURES")
print("=" * 60)

# Create and train the model
# max_iter=1000 = allow up to 1000 gradient descent steps
# class_weight='balanced' = automatically handles class imbalance
#   by giving fraud cases more weight during training
model_A = LogisticRegression(max_iter=1000, class_weight='balanced', 
                             random_state=42)
model_A.fit(X_train_scaled, y_train)   # THIS is where weights are learned

# Generate predictions
# predict() returns 0 or 1 (applies 0.5 threshold by default)
# predict_proba() returns probability for each class — we want column 1 (fraud probability)
y_pred_A       = model_A.predict(X_test_scaled)
y_prob_A       = model_A.predict_proba(X_test_scaled)[:, 1]   # Fraud probability

# Calculate metrics
precision_A = precision_score(y_test, y_pred_A, zero_division=0)
recall_A    = recall_score(y_test, y_pred_A, zero_division=0)
f1_A        = f1_score(y_test, y_pred_A, zero_division=0)

# ROC curve — returns arrays of FPR, TPR at each threshold
fpr_A, tpr_A, _ = roc_curve(y_test, y_prob_A)
auc_A_test      = auc(fpr_A, tpr_A)

# Training AUC — to check generalisation gap
y_prob_A_train       = model_A.predict_proba(X_train_scaled)[:, 1]
fpr_A_tr, tpr_A_tr, _ = roc_curve(y_train, y_prob_A_train)
auc_A_train          = auc(fpr_A_tr, tpr_A_tr)

print(f"\nPrecision : {precision_A:.3f}  — of all fraud flags, {precision_A*100:.1f}% were real fraud")
print(f"Recall    : {recall_A:.3f}  — of all real frauds, {recall_A*100:.1f}% were caught")
print(f"F1 Score  : {f1_A:.3f}")
print(f"\nAUC (train): {auc_A_train:.3f}")
print(f"AUC (test) : {auc_A_test:.3f}")
print(f"Generalisation gap: {auc_A_train - auc_A_test:.3f}")

# Confusion matrix
cm_A = confusion_matrix(y_test, y_pred_A)
print(f"\nConfusion Matrix:")
print(f"  True Negatives  (Legit caught) : {cm_A[0,0]}")
print(f"  False Positives (Legit blocked): {cm_A[0,1]}")
print(f"  False Negatives (Fraud missed) : {cm_A[1,0]}")
print(f"  True Positives  (Fraud caught) : {cm_A[1,1]}")

# ============================================================
# SECTION 4: FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE — WHICH VARIABLES MATTER MOST?")
print("=" * 60)

# model.coef_ = the learned weights for each feature
# We take absolute value — sign tells direction, magnitude tells importance
importance = pd.Series(
    np.abs(model_A.coef_[0]),
    index=feature_cols
).sort_values(ascending=False)

print("\nTop 12 most important features:")
for feat, val in importance.head(12).items():
    bar = "█" * int(val * 8)
    print(f"  {feat:8s}  {bar:<35} weight={val:.3f}")

# Select top 12 features for Model B
top12_features = importance.head(12).index.tolist()
print(f"\nTop 12 selected: {top12_features}")

# ============================================================
# SECTION 5: MODEL B — TOP 12 FEATURES ONLY
# ============================================================

print("\n" + "=" * 60)
print("MODEL B — TOP 12 FEATURES ONLY")
print("=" * 60)

# Select only top 12 columns
X_train_12 = X_train[top12_features]
X_test_12  = X_test[top12_features]

# Scale again (only on selected features)
scaler_12       = StandardScaler()
X_train_12_sc   = scaler_12.fit_transform(X_train_12)
X_test_12_sc    = scaler_12.transform(X_test_12)

# Train Model B
model_B = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model_B.fit(X_train_12_sc, y_train)

y_pred_B = model_B.predict(X_test_12_sc)
y_prob_B = model_B.predict_proba(X_test_12_sc)[:, 1]

precision_B = precision_score(y_test, y_pred_B, zero_division=0)
recall_B    = recall_score(y_test, y_pred_B, zero_division=0)
f1_B        = f1_score(y_test, y_pred_B, zero_division=0)

fpr_B, tpr_B, _ = roc_curve(y_test, y_prob_B)
auc_B_test      = auc(fpr_B, tpr_B)

y_prob_B_train         = model_B.predict_proba(X_train_12_sc)[:, 1]
fpr_B_tr, tpr_B_tr, _  = roc_curve(y_train, y_prob_B_train)
auc_B_train            = auc(fpr_B_tr, tpr_B_tr)

print(f"\nPrecision : {precision_B:.3f}")
print(f"Recall    : {recall_B:.3f}")
print(f"F1 Score  : {f1_B:.3f}")
print(f"\nAUC (train): {auc_B_train:.3f}")
print(f"AUC (test) : {auc_B_test:.3f}")
print(f"Generalisation gap: {auc_B_train - auc_B_test:.3f}")

# ============================================================
# SECTION 6: MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MODEL A vs MODEL B — GENERALISATION GAP TEST")
print("=" * 60)

print(f"""
{'Metric':<25} {'Model A (28 feat)':<22} {'Model B (12 feat)'}
{'-'*65}
{'Precision':<25} {precision_A:<22.3f} {precision_B:.3f}
{'Recall':<25} {recall_A:<22.3f} {recall_B:.3f}
{'F1 Score':<25} {f1_A:<22.3f} {f1_B:.3f}
{'AUC Train':<25} {auc_A_train:<22.3f} {auc_B_train:.3f}
{'AUC Test':<25} {auc_A_test:<22.3f} {auc_B_test:.3f}
{'Generalisation Gap':<25} {auc_A_train-auc_A_test:<22.3f} {auc_B_train-auc_B_test:.3f}
""")

winner = "B (12 features)" if (auc_B_train - auc_B_test) < (auc_A_train - auc_A_test) else "A (28 features)"
print(f"Deploy to production: Model {winner}")
print(f"Reason: Smaller generalisation gap = better real-world performance")

# ============================================================
# SECTION 7: VISUALISATIONS
# ============================================================

fig = plt.figure(figsize=(16, 12))
fig.suptitle('Week 2 — Logistic Regression Fraud Model\nAUC-ROC, Feature Importance, Model Comparison',
             fontsize=13, fontweight='bold')

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# --- Chart 1: ROC Curve both models ---
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(fpr_A, tpr_A, color='steelblue', lw=2.5,
         label=f'Model A — 28 features (AUC={auc_A_test:.3f})')
ax1.plot(fpr_B, tpr_B, color='crimson', lw=2.5, linestyle='--',
         label=f'Model B — 12 features (AUC={auc_B_test:.3f})')
ax1.plot([0,1],[0,1], 'gray', lw=1, linestyle=':', label='Random (AUC=0.5)')
ax1.fill_between(fpr_B, tpr_B, alpha=0.08, color='crimson')
ax1.set_xlabel('False Positive Rate (FPR)')
ax1.set_ylabel('True Positive Rate (TPR)')
ax1.set_title('ROC Curve — Model A vs Model B')
ax1.legend(loc='lower right', fontsize=10)
ax1.set_xlim([0,1]); ax1.set_ylim([0,1])
ax1.grid(True, alpha=0.3)

# --- Chart 2: Generalisation Gap ---
ax2 = fig.add_subplot(gs[0, 2])
models    = ['Model A\n28 features', 'Model B\n12 features']
train_auc = [auc_A_train, auc_B_train]
test_auc  = [auc_A_test, auc_B_test]
x = np.arange(len(models))
w = 0.35
bars1 = ax2.bar(x - w/2, train_auc, w, label='Train AUC', color='steelblue', alpha=0.8)
bars2 = ax2.bar(x + w/2, test_auc,  w, label='Test AUC',  color='coral',     alpha=0.8)
ax2.set_ylabel('AUC Score')
ax2.set_title('Generalisation Gap\n(smaller = better)')
ax2.set_xticks(x); ax2.set_xticklabels(models, fontsize=9)
ax2.set_ylim([0.5, 1.05])
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3, axis='y')
for bar in bars1: ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
for bar in bars2: ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

# --- Chart 3: Feature Importance (top 15) ---
ax3 = fig.add_subplot(gs[1, :2])
top15 = importance.head(15)
colors = ['crimson' if f in top12_features else 'steelblue' for f in top15.index]
ax3.barh(top15.index[::-1], top15.values[::-1], color=colors[::-1], alpha=0.85)
ax3.set_xlabel('Absolute Weight (importance)')
ax3.set_title('Feature Importance — Top 15\n(red = selected for Model B)')
ax3.grid(True, alpha=0.3, axis='x')

# --- Chart 4: Precision / Recall / F1 comparison ---
ax4 = fig.add_subplot(gs[1, 2])
metrics       = ['Precision', 'Recall', 'F1']
scores_A      = [precision_A, recall_A, f1_A]
scores_B      = [precision_B, recall_B, f1_B]
x2 = np.arange(len(metrics))
ax4.bar(x2 - w/2, scores_A, w, label='Model A', color='steelblue', alpha=0.8)
ax4.bar(x2 + w/2, scores_B, w, label='Model B', color='crimson',   alpha=0.8)
ax4.set_ylabel('Score')
ax4.set_title('Precision / Recall / F1\nModel A vs B')
ax4.set_xticks(x2); ax4.set_xticklabels(metrics)
ax4.set_ylim([0, 1.1])
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')

plt.savefig(os.path.join(OUT_DIR, 'week02_auc_roc_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# SECTION 8: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("WEEK 2 COMPLETE — KEY LEARNINGS")
print("=" * 60)
print(f"""
1. LOGISTIC REGRESSION
   Weights learned via gradient descent on {len(X_train)} transactions
   Sigmoid converts weighted sum → probability 0–1

2. METRICS ON TEST SET
   Model A: Precision={precision_A:.2f} | Recall={recall_A:.2f} | F1={f1_A:.2f} | AUC={auc_A_test:.3f}
   Model B: Precision={precision_B:.2f} | Recall={recall_B:.2f} | F1={f1_B:.2f} | AUC={auc_B_test:.3f}

3. GENERALISATION GAP
   Model A gap: {auc_A_train-auc_A_test:.3f}  ({'overfit — risky' if auc_A_train-auc_A_test > 0.05 else 'acceptable'})
   Model B gap: {auc_B_train-auc_B_test:.3f}  ({'overfit — risky' if auc_B_train-auc_B_test > 0.05 else 'acceptable'})

4. TOP 3 FRAUD FEATURES: {', '.join(importance.head(3).index.tolist())}
   These carry the strongest fraud signal in this dataset

5. PRODUCTION DECISION
   Deploy Model {'B' if (auc_B_train-auc_B_test) < (auc_A_train-auc_A_test) else 'A'}
   Reason: Better generalisation = more reliable on unseen transactions

Chart saved → outputs/week02_auc_roc_analysis.png
""")
