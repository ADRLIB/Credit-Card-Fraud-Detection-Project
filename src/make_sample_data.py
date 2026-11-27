"""Generate a synthetic dataset with the same columns as the Kaggle file.

Useful for testing the pipeline before downloading the real data.
The numbers are random, so model scores on this data mean nothing.

    python -m src.make_sample_data --rows 20000
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, SAMPLE_DATA_PATH

MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "restaurant", "online_retail", "travel",
    "entertainment", "health", "electronics", "atm_withdrawal", "other",
]


def make_sample_data(n_rows: int = 20_000, fraud_rate: float = 0.01, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n_rows) < fraud_rate).astype(int)

    V = rng.normal(size=(n_rows, 28))
    # Make fraud rows look different on a few features so there's a signal to learn.
    shift = np.zeros(28)
    shift[[0, 2, 3, 9, 11, 13, 16]] = [-2.0, -2.5, 2.0, -1.5, -2.5, -3.0, -2.0]
    V[y == 1] += shift + rng.normal(scale=1.0, size=(y.sum(), 28))

    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n_rows)).round())
    df["Amount"] = rng.lognormal(mean=3.0, sigma=1.3, size=n_rows).round(2)
    df["Class"] = y
    # The Kaggle file has no merchant info. This column exists only so the SQL analysis
    # has something to group by. It is assigned uniformly at random, so it carries no fraud
    # signal. Drawn last so the other columns stay identical for a given seed.
    df["merchant_category"] = rng.choice(MERCHANT_CATEGORIES, size=n_rows)
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--fraud-rate", type=float, default=0.01)
    parser.add_argument("--out", default=SAMPLE_DATA_PATH)
    args = parser.parse_args(argv)

    df = make_sample_data(args.rows, args.fraud_rate)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows ({int(df['Class'].sum())} fraud) to {args.out}")


if __name__ == "__main__":
    main()
