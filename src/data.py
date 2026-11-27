"""Loading and splitting the dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE, VAL_SIZE


def load_data(path: str | Path, columns: list[str] | None = None, optional=()) -> pd.DataFrame:
    """Read the transactions CSV and check it has the expected columns.

    columns: required columns to read (default: model features + target).
    optional: extra columns to read if present; missing ones are not an error.
    """
    required = columns or [*FEATURES, TARGET]
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) into the data/ folder,\n"
            "or run `python -m src.make_sample_data` and pass --data data/sample_creditcard.csv."
        )

    wanted = {*required, *optional}
    df = pd.read_csv(path, usecols=lambda c: c in wanted)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df


def split_data(df: pd.DataFrame, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=RANDOM_STATE):
    """Split into train / validation / test sets.

    Splits are *stratified* so each set keeps the same (tiny) fraud rate.
    Without stratification a random split could end up with almost no fraud in one set.
    """
    X = df[FEATURES]
    y = df[TARGET]

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # val_size is a fraction of the full dataset, so rescale it for the remaining data.
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, stratify=y_rest, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
