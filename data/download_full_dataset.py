"""
=============================================================================
ONE-CLICK DOWNLOAD: Full Credit Card Fraud Dataset (284,807 rows)
=============================================================================

BEFORE RUNNING:
  1. Create a free Kaggle account: https://www.kaggle.com
  2. Go to: https://www.kaggle.com/settings → "API" → "Create New Token"
  3. This downloads a file called kaggle.json
  4. Place kaggle.json in:
       Windows: C:/Users/YourName/.kaggle/kaggle.json
       Mac/Linux: ~/.kaggle/kaggle.json

THEN RUN:
  pip install kaggle
  python3 download_full_dataset.py

ALTERNATIVE (no code needed):
  Direct download link:
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/download
  → Save as: creditcard_full.csv in this folder

DATASET DETAILS:
  Source:  Kaggle / ULB Machine Learning Group
  Rows:    284,807 transactions (2 days of European card transactions)
  Fraud:   492 cases (0.172%)
  Columns: Time, V1-V28 (PCA), Amount, Class
  Size:    ~150 MB unzipped
=============================================================================
"""

import subprocess
import os
import sys
import zipfile

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

def download_via_kaggle_api():
    """Try to download using the Kaggle CLI (requires kaggle.json)"""
    try:
        subprocess.run(['kaggle', '--version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Kaggle CLI not found. Install it: pip install kaggle")
        return False

    print("Downloading from Kaggle API...")
    result = subprocess.run(
        ['kaggle', 'datasets', 'download', 'mlg-ulb/creditcardfraud',
         '--path', THIS_DIR, '--unzip'],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("Download complete!")
        return True
    else:
        print(f"API error: {result.stderr}")
        return False

def download_via_huggingface():
    """Fallback: download from HuggingFace (same dataset, no auth needed)"""
    try:
        import urllib.request
        url = ('https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection'
               '/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet')
        out = os.path.join(THIS_DIR, 'creditcard_full.parquet')
        print(f"Downloading from HuggingFace (~78 MB)...")
        urllib.request.urlretrieve(url, out)
        # Convert parquet to CSV
        import pandas as pd
        df = pd.read_parquet(out)
        csv_out = os.path.join(THIS_DIR, 'creditcard_full.csv')
        df.to_csv(csv_out, index=False)
        os.remove(out)
        print(f"Saved: {csv_out} ({df.shape[0]:,} rows)")
        return True
    except Exception as e:
        print(f"HuggingFace download failed: {e}")
        return False

if __name__ == '__main__':
    print("=" * 60)
    print("Downloading full Credit Card Fraud dataset...")
    print("=" * 60)

    success = download_via_kaggle_api()
    if not success:
        print("\nTrying HuggingFace mirror...")
        success = download_via_huggingface()

    if not success:
        print("""
Manual download:
  1. Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  2. Click "Download" (requires free Kaggle account)
  3. Unzip and place creditcard.csv in this folder
  4. Rename to: creditcard_full.csv
""")
    else:
        print("\nTo use the full dataset, edit week01_fraud_eda.py:")
        print("  Change:  DATA_FILE = ... 'creditcard_sample.csv'")
        print("  To:      DATA_FILE = ... 'creditcard_full.csv'")
