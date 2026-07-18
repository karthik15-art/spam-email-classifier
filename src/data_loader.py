"""
data_loader.py
--------------
Loads a labeled email dataset from CSV into a pandas DataFrame.

Expected CSV columns:
    label : 'spam'/'ham' (or 1/0)
    text  : the raw email content
"""

import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """Load and lightly validate the dataset."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={c: c.lower() for c in df.columns})

    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError("CSV must contain 'label' and 'text' columns.")

    # Normalize label to binary: 1 = spam, 0 = ham
    df["label"] = df["label"].map(lambda x: 1 if str(x).strip().lower() in ("spam", "1") else 0)

    df = df.dropna(subset=["text"]).reset_index(drop=True)
    return df
