import numpy as np
import pandas as pd


def split_by_case(train_csv: str, valid_csv: str, train_frac: float = 0.90, seed: int = 42):
    """Split CT-RATE training cases by CaseID; preserve the official held-out split."""
    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)

    cases = train_df["CaseID"].astype(str).unique()
    shuffled = np.random.RandomState(seed).permutation(cases)
    n_train = int(len(shuffled) * train_frac)
    train_cases = set(shuffled[:n_train])
    val_cases = set(shuffled[n_train:])

    train_split = train_df[train_df["CaseID"].isin(train_cases)].copy()
    val_split = train_df[train_df["CaseID"].isin(val_cases)].copy()
    test_split = valid_df.copy()
    return train_split, val_split, test_split
