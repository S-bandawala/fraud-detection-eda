"""
Generates a realistic 1,000-row sample dataset for practice.
Mimics the ULB Credit Card Fraud dataset structure.
Run: python3 generate_sample.py
"""
import numpy as np
import pandas as pd
import random

random.seed(42)
np.random.seed(42)

N_LEGIT   = 950
N_FRAUD   = 50   # ~5% fraud rate for practice (real: 0.17%)

def make_legit(n):
    data = {}
    data['Time']   = np.sort(np.random.randint(0, 172800, n))
    for i in range(1, 29):
        data[f'V{i}'] = np.random.normal(0, 1, n)
    data['Amount'] = np.abs(np.random.lognormal(3.5, 1.5, n)).round(2)
    data['Class']  = 0
    return pd.DataFrame(data)

def make_fraud(n):
    data = {}
    data['Time']   = np.random.randint(0, 172800, n)
    # Fraud has slightly different distribution on key PCA components
    for i in range(1, 29):
        shift = np.random.uniform(-2, 2)
        data[f'V{i}'] = np.random.normal(shift, 1.2, n)
    data['Amount'] = np.abs(np.random.lognormal(2.0, 1.8, n)).round(2)
    data['Class']  = 1
    return pd.DataFrame(data)

df = pd.concat([make_legit(N_LEGIT), make_fraud(N_FRAUD)], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv('creditcard_sample.csv', index=False)

print(f"Sample dataset created: {len(df)} rows")
print(f"  Legitimate: {(df.Class==0).sum()}")
print(f"  Fraud:      {(df.Class==1).sum()}")
print(f"  Fraud rate: {df.Class.mean()*100:.1f}%")
print(f"  Columns: {list(df.columns)}")
