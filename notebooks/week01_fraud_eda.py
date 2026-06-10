"""
=============================================================================
PROJECT 1: CREDIT CARD FRAUD DETECTION
Week 1 — Exploratory Data Analysis (EDA)
=============================================================================

WHAT THIS FILE IS:
  A learning script that teaches Python by doing real fraud analysis.
  Every line of code has a comment explaining WHAT it does and WHY.
  You already understand fraud from your Amex days — this just gives
  you the coding vocabulary to express that understanding.

HOW TO USE:
  Run the whole file:    python3 week01_fraud_eda.py
  Run section by section: copy-paste blocks into a Python terminal

DATASET:
  Using sample data for now. To use the full 284K-row dataset:
  -> Run: python3 ../data/download_full_dataset.py
  -> Then change DATA_FILE below to 'creditcard_full.csv'
=============================================================================
"""

# ============================================================
# SECTION 0: IMPORTS — the tools we're bringing into our script
# ============================================================

import pandas as pd          # The Swiss Army knife for data tables (like Excel, but in code)
import numpy as np           # Math and number operations
import matplotlib.pyplot as plt   # Drawing charts
import seaborn as sns        # Better-looking charts built on matplotlib
import os                    # File path operations

# ============================================================
# SECTION 1: LOAD THE DATA
# ============================================================

# __file__ = this script's own path. We use it to build paths relative to this file.
# This means the script works from any folder you run it from.
THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(THIS_DIR, '..', 'data', 'creditcard_sample.csv')
OUT_DIR   = os.path.join(THIS_DIR, '..', 'outputs')

os.makedirs(OUT_DIR, exist_ok=True)   # Create outputs/ folder if it doesn't exist

# pd.read_csv() loads a CSV file into a DataFrame — a table you can query and manipulate
df = pd.read_csv(DATA_FILE)

print("=" * 60)
print("STEP 1: DATA LOADED")
print("=" * 60)

# .shape returns (rows, columns) — like checking the size of your dataset
print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# .head() shows the first 5 rows — always the first thing you look at
print("\nFirst 3 rows:")
print(df.head(3).to_string())

# ============================================================
# SECTION 2: UNDERSTAND THE COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("STEP 2: WHAT ARE THESE COLUMNS?")
print("=" * 60)

"""
CONTEXT (what you'd know from working at Amex):
  - Time:     seconds elapsed since the first transaction in this dataset
  - V1–V28:   PCA-transformed features (anonymized for confidentiality)
               Real data would have: merchant category, location, device, etc.
               PCA compresses all that into 28 numbers while hiding raw data
  - Amount:   transaction amount in EUR
  - Class:    0 = legitimate | 1 = FRAUD  ← this is what we're predicting
"""

# .dtypes shows the data type of each column (int, float, object/string, etc.)
print("\nColumn data types:")
print(df.dtypes)

# .describe() gives you min, max, mean, std, quartiles — a statistical summary
# This is the equivalent of pivot table statistics in Excel
print("\nStatistical summary of Amount and Class:")
print(df[['Amount', 'Class', 'Time']].describe().round(2))

# ============================================================
# SECTION 3: CHECK FOR PROBLEMS (Data Quality Audit)
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: DATA QUALITY CHECK")
print("=" * 60)

# .isnull().sum() counts missing values per column
missing = df.isnull().sum()
print(f"\nMissing values: {missing.sum()} total")   # Good data has 0 here

# .duplicated().sum() counts duplicate rows
dupes = df.duplicated().sum()
print(f"Duplicate rows: {dupes}")

print("\n[ANALYST INSIGHT] This dataset is clean — real-world data never is.")
print("  At Amex, you'd also check: timestamp gaps, impossible amounts (negative),")
print("  cards that appear in two cities simultaneously, etc.")

# ============================================================
# SECTION 4: THE CORE FRAUD PROBLEM — CLASS IMBALANCE
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: HOW MUCH FRAUD DO WE HAVE?")
print("=" * 60)

# .value_counts() counts occurrences of each unique value
class_counts = df['Class'].value_counts()
fraud_rate   = df['Class'].mean() * 100   # mean of 0/1 column = percentage of 1s

print(f"\nLegitimate (0): {class_counts[0]:,}")
print(f"Fraud (1):      {class_counts[1]:,}")
print(f"Fraud rate:     {fraud_rate:.2f}%")

print("""
[ANALYST INSIGHT — THIS IS THE KEY PROBLEM]
  Class imbalance = most rows are legitimate, very few are fraud.
  In production (real Amex data): fraud rate is ~0.17% (1 in 600).

  Why does this matter?
  → A model that says "never fraud" would be 99.83% accurate — but useless!
  → We need precision/recall metrics, not accuracy
  → This is why fraud teams use F1-score and AUC-ROC, not raw accuracy

  [HYPOTHESIS TO TEST LATER]
  H1: Fraud transactions have different Amount distributions than legit ones
  H2: Fraud peaks at certain times of day (night? early morning?)
  H3: A few PCA components (V1, V3, V14 typically) drive most fraud signal
""")

# ============================================================
# SECTION 5: VISUALIZE — FRAUD vs LEGITIMATE AMOUNTS
# ============================================================

print("=" * 60)
print("STEP 5: VISUALIZING FRAUD PATTERNS")
print("=" * 60)

# Split into two groups for comparison
legit = df[df['Class'] == 0]   # Filter rows where Class == 0
fraud = df[df['Class'] == 1]   # Filter rows where Class == 1

print(f"\nLegitimate transaction amounts:")
print(f"  Mean:   £{legit['Amount'].mean():.2f}")
print(f"  Median: £{legit['Amount'].median():.2f}")
print(f"  Max:    £{legit['Amount'].max():.2f}")

print(f"\nFraud transaction amounts:")
print(f"  Mean:   £{fraud['Amount'].mean():.2f}")
print(f"  Median: £{fraud['Amount'].median():.2f}")
print(f"  Max:    £{fraud['Amount'].max():.2f}")

# --- Chart 1: Class Distribution (Bar chart) ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))   # 2x2 grid of charts
fig.suptitle('Fraud Detection — Week 1 EDA\n(Sample Dataset)', fontsize=14, fontweight='bold')

# axes[0,0] = top-left chart
ax = axes[0, 0]
class_counts.plot(kind='bar', ax=ax, color=['steelblue', 'crimson'], edgecolor='black')
ax.set_title('Class Distribution (0=Legit, 1=Fraud)')
ax.set_xlabel('Class')
ax.set_ylabel('Count')
ax.set_xticklabels(['Legitimate', 'Fraud'], rotation=0)
# Add count labels on top of bars
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=10)

# --- Chart 2: Amount distribution by class (Box plot) ---
# Box plot shows median, quartiles, and outliers — great for comparing distributions
ax = axes[0, 1]
df.boxplot(column='Amount', by='Class', ax=ax)
ax.set_title('Transaction Amount by Class')
ax.set_xlabel('Class (0=Legit, 1=Fraud)')
ax.set_ylabel('Amount (EUR)')
# Cap y-axis to see the main distribution (outliers stretch the chart otherwise)
ax.set_ylim(0, df['Amount'].quantile(0.99))
plt.sca(ax)
plt.title('Transaction Amount by Class')

# --- Chart 3: Amount histogram — overlapping legit vs fraud ---
ax = axes[1, 0]
# alpha = transparency (0=invisible, 1=solid). Overlap needs transparency.
ax.hist(legit['Amount'], bins=50, alpha=0.6, color='steelblue', label='Legitimate', density=True)
ax.hist(fraud['Amount'], bins=50, alpha=0.7, color='crimson',   label='Fraud',      density=True)
ax.set_title('Amount Distribution: Legit vs Fraud')
ax.set_xlabel('Amount (EUR)')
ax.set_ylabel('Density')
ax.set_xlim(0, df['Amount'].quantile(0.97))
ax.legend()

# --- Chart 4: Fraud over Time ---
ax = axes[1, 1]
# pd.cut() divides Time into equal buckets (bins) — like time buckets in a pivot table
df['Time_Hour'] = (df['Time'] / 3600).astype(int)   # Convert seconds to hours
hourly_fraud = df.groupby('Time_Hour')['Class'].mean() * 100   # Fraud rate per hour

ax.plot(hourly_fraud.index, hourly_fraud.values, color='crimson', linewidth=2)
ax.fill_between(hourly_fraud.index, hourly_fraud.values, alpha=0.2, color='crimson')
ax.set_title('Fraud Rate by Hour of Day')
ax.set_xlabel('Hour (since dataset start)')
ax.set_ylabel('Fraud Rate (%)')

plt.tight_layout()
chart_path = os.path.join(OUT_DIR, 'week01_eda_charts.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nChart saved → {chart_path}")

# ============================================================
# SECTION 6: FEATURE ANALYSIS — Which V columns matter most?
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: WHICH FEATURES DIFFER MOST BETWEEN FRAUD AND LEGIT?")
print("=" * 60)

# Calculate mean of each column for fraud vs legit, then find the difference
# This is a simple but powerful way to find "discriminating features"
mean_diff = (fraud.drop(columns=['Time', 'Amount', 'Class']).mean() -
             legit.drop(columns=['Time', 'Amount', 'Class']).mean()).abs()
mean_diff = mean_diff.sort_values(ascending=False)

print("\nTop 10 features with biggest gap between fraud and legitimate:")
for feat, val in mean_diff.head(10).items():
    bar = "█" * int(val * 5)    # Simple ASCII bar chart in the terminal
    print(f"  {feat:4s}  {bar:<30} Δmean={val:.3f}")

print("""
[ANALYST INSIGHT]
  Features with large mean differences = better at separating fraud from legit.
  In real fraud models (like at Amex), V14, V10, V12 are typically strongest.
  This is because they capture behavioral patterns like:
    - Transaction velocity (many transactions in short time)
    - Geographic anomalies (card used in two countries simultaneously)
    - Merchant category mismatch (luxury goods on a grocery card)
""")

# ============================================================
# SECTION 7: CORRELATION HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 10))
# .corr() computes the correlation matrix — how much each pair of columns moves together
# For fraud detection: we want features that correlate with Class but not with each other
corr_cols = [f'V{i}' for i in range(1, 15)] + ['Amount', 'Class']
corr_matrix = df[corr_cols].corr()

sns.heatmap(corr_matrix, ax=ax, cmap='RdBu_r', center=0,
            annot=False, linewidths=0.3, vmin=-1, vmax=1)
ax.set_title('Feature Correlation Heatmap (V1–V14 + Amount + Class)\n'
             'Strong Class correlations = useful fraud signals', fontsize=11)

corr_path = os.path.join(OUT_DIR, 'week01_correlation_heatmap.png')
plt.savefig(corr_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Correlation heatmap saved → {corr_path}")

# ============================================================
# SECTION 8: SUMMARY — YOUR FIRST ANALYTICAL FINDINGS
# ============================================================

print("\n" + "=" * 60)
print("WEEK 1 ANALYSIS SUMMARY")
print("=" * 60)

top3_features = mean_diff.head(3).index.tolist()
print(f"""
Dataset: {df.shape[0]:,} transactions | {df.Class.sum()} fraud cases | {fraud_rate:.1f}% fraud rate

Key findings:
  1. CLASS IMBALANCE: Only {fraud_rate:.1f}% fraud — accuracy is a misleading metric here
  2. AMOUNT SIGNAL: Fraud amounts (median £{fraud['Amount'].median():.0f}) differ from
     legit (median £{legit['Amount'].median():.0f})
  3. TOP FEATURES: {top3_features[0]}, {top3_features[1]}, {top3_features[2]} show
     the strongest separation between fraud and legit transactions

Next steps (Week 2):
  □ Build a simple Logistic Regression model as baseline
  □ Understand precision vs recall tradeoff in fraud context
  □ Try threshold tuning — in fraud detection, we prefer false positives over missed fraud
  □ Download the full 284K-row dataset for more robust analysis

Files saved:
  → outputs/week01_eda_charts.png
  → outputs/week01_correlation_heatmap.png
""")

print("Run complete. Open the outputs/ folder to see your charts.")
