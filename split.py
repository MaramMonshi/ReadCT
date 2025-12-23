import pandas as pd
import numpy as np

def split_by_case(train_csv: str, valid_csv: str, train_frac: float = 0.90, seed: int = 42):
    """
    1) Read train_sub.csv and valid_sub.csv
    2) Split train_sub by UNIQUE CaseID into Train/Val = 90/10
    3) Test = valid_sub (unchanged)
    4) Return (train_df, val_df, test_df) — no files are written
    """
    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)

    cases = train_df["CaseID"].astype(str).unique()
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(cases)

    n_train = int(len(shuffled) * train_frac)
    train_cases = set(shuffled[:n_train])
    val_cases   = set(shuffled[n_train:])

    train_split = train_df[train_df["CaseID"].isin(train_cases)].copy()
    val_split   = train_df[train_df["CaseID"].isin(val_cases)].copy()
    test_split  = valid_df.copy()

    return train_split, val_split, test_split
