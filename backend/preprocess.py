"""Day 4: clean and normalise the data for the PINN model."""
import numpy as np
import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
    num = num.dropna(axis=1, how="all").drop_duplicates()
    if num.empty:
        raise ValueError("No usable numeric data")
    return num.fillna(num.median()).reset_index(drop=True)


def split(df: pd.DataFrame, test_size=0.2, seed=42):
    if len(df) < 2:
        raise ValueError("Need at least 2 rows to split")
    idx = np.random.default_rng(seed).permutation(len(df))
    n = max(1, int(len(df) * test_size))
    return df.iloc[idx[n:]], df.iloc[idx[:n]]


def normalise(train: pd.DataFrame, test: pd.DataFrame):
    low = train.min()
    span = (train.max() - low).replace(0, 1)
    return (train - low) / span, (test - low) / span
