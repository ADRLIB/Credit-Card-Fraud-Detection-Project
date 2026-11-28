"""Load transactions into SQLite and run the fraud-rate queries in sql/.

Writes Tableau-ready CSVs to reports/tableau/:
  fraud_rates.csv    one row per (dimension, bucket): hour, amount band, merchant
  pattern_tests.csv  per dimension: is the difference between buckets real or chance?

    python -m src.sql_analysis --data data/sample_creditcard.csv
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_DATA_PATH, DEFAULT_DB_PATH, SQL_DIR, TABLEAU_DIR, TARGET
from src.data import load_data

# Only these columns are used by the SQL; loading V1-V28 too would waste time and disk.
SQL_COLUMNS = ["Time", "Amount", TARGET]
MERCHANT_COLUMN = "merchant_category"  # optional: the Kaggle mlg-ulb file has none

SCHEMA_SQL = "01_schema.sql"
RATE_QUERIES = [
    "02_fraud_by_hour.sql",
    "03_fraud_by_amount.sql",
    "04_fraud_by_merchant.sql",  # returns no rows when there is no merchant data
]

# Buckets with fewer fraud cases than this get flagged: their rate is too noisy to act on.
MIN_FRAUDS = 30


def load_to_sqlite(csv_path: str | Path, db_path: str | Path) -> sqlite3.Connection:
    """Load the CSV into a fresh database and build the derived `tx` and `overall` tables."""
    df = load_data(csv_path, columns=SQL_COLUMNS, optional=[MERCHANT_COLUMN])
    if MERCHANT_COLUMN not in df.columns:
        df[MERCHANT_COLUMN] = None  # keeps the schema uniform; the merchant query then returns nothing

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)  # derived file: rebuild from scratch every run
    conn = sqlite3.connect(db_path)
    df.to_sql("transactions", conn, index=False)
    conn.executescript((SQL_DIR / SCHEMA_SQL).read_text())
    return conn


def run_query(conn: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query((SQL_DIR / name).read_text(), conn)


def fraud_rates(conn: sqlite3.Connection) -> pd.DataFrame:
    # Drop empty results (e.g. merchant query on data without merchants): concatenating an
    # empty frame turns the numeric columns into object dtype, which breaks the chi-square test.
    results = [r for r in (run_query(conn, q) for q in RATE_QUERIES) if not r.empty]
    rates = pd.concat(results, ignore_index=True)
    rates["low_sample"] = (rates["frauds"] < MIN_FRAUDS).astype(int)
    return rates


def pattern_tests(rates: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test per dimension: does the fraud rate really differ across its buckets?

    A small p-value (< 0.05) means the differences are unlikely to be chance. On random
    data some bucket will always look risky; this is the check against acting on that.
    """
    from scipy.stats import chi2_contingency

    rows = []
    for dim, g in rates.groupby("dimension", sort=False):
        table = [g["frauds"].to_numpy(), (g["transactions"] - g["frauds"]).to_numpy()]
        chi2, p, dof, _ = chi2_contingency(table)
        rows.append({
            "dimension": dim,
            "chi2": round(chi2, 3),
            "dof": dof,
            "p_value": round(p, 4),
            "pattern_is_real": int(p < 0.05),
            "riskiest_bucket": g.loc[g["lift"].idxmax(), "bucket"],
            "max_lift": g["lift"].max(),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    parser.add_argument("--out-dir", default=TABLEAU_DIR)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = load_to_sqlite(args.data, args.db)
    try:
        rates = fraud_rates(conn)
    finally:
        conn.close()
    if MERCHANT_COLUMN not in set(rates["dimension"]):
        print("No merchant_category data; skipped the merchant breakdown.\n")

    rates.to_csv(out_dir / "fraud_rates.csv", index=False)
    tests = pattern_tests(rates)
    tests.to_csv(out_dir / "pattern_tests.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_rows", 100):
        for dim, group in rates.groupby("dimension", sort=False):
            print(f"== {dim} ==")
            print(group.drop(columns="dimension").to_string(index=False), "\n")
        print("== is the pattern real? (chi-square, p < 0.05) ==")
        print(tests.to_string(index=False), "\n")
    print(f"Wrote fraud_rates.csv and pattern_tests.csv to {out_dir}")


if __name__ == "__main__":
    main()
