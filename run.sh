#!/usr/bin/env bash
# Run the whole pipeline: train, score transactions, SQL fraud-rate analysis, dashboard.
#
#   ./run.sh                              # uses data/creditcard.csv
#   ./run.sh data/sample_creditcard.csv   # or any CSV with the same columns
set -euo pipefail

cd "$(dirname "$0")"
DATA="${1:-data/creditcard.csv}"

# Set up the virtual environment on first run.
if [ ! -d .venv ]; then
    echo "==> Creating virtual environment and installing dependencies"
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
fi
source .venv/bin/activate

if [ ! -f "$DATA" ]; then
    echo "Data file not found: $DATA" >&2
    echo "Download it:  kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip" >&2
    echo "Or make a synthetic sample:  python -m src.make_sample_data" >&2
    exit 1
fi

echo "==> 1/4 Training models on $DATA"
python -m src.train --compare --data "$DATA"

echo
echo "==> 2/4 Scoring transactions"
python -m src.predict --input "$DATA" --output reports/predictions.csv

echo
echo "==> 3/4 SQL fraud-rate analysis"
python -m src.sql_analysis --data "$DATA"

echo
echo "==> 4/4 Building dashboard"
python -m src.dashboard

echo
echo "Done. Model: models/fraud_model.joblib"
echo "      Metrics: reports/metrics.json"
echo "      Predictions: reports/predictions.csv"
echo "      Tableau CSVs: reports/tableau/"
echo "      Dashboard: reports/dashboard.html  (open it in a browser)"
