# preprocessing.py
import pandas as pd
import keras

def load_and_clean_data(filepath):
    """
    Loads bank dataset, drops invalid rows, and removes noisy columns.
    Returns cleaned X (features) and y (target).
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 1. Drop rows with missing targets
    df = df.dropna(subset=['TARGET'])
    
    # 2. DYNAMIC FEATURE DROPPING
    # Find columns with >= 50% missing data
    missing_pct = (df.isnull().sum() / len(df)) * 100
    cols_to_drop_missing = missing_pct[missing_pct >= 50].index.tolist()
    
    # Find constant columns (1 or 0 unique values)
    cols_to_drop_constant = [col for col in df.columns if df[col].nunique() <= 1]
    
    # High cardinality columns that act as noise
    cols_to_drop_cardinal = ['CLNT_JOB_POSITION']
    
    # Combine all lists and drop them
    all_cols_to_drop = list(set(cols_to_drop_missing + cols_to_drop_constant + cols_to_drop_cardinal))
    print(f"Dropping {len(all_cols_to_drop)} useless/noisy columns.")
    
    # 3. Create X and y
    X = df.drop(columns=['TARGET', 'ID'] + all_cols_to_drop, errors='ignore')
    y = df['TARGET']
    
    return X, y