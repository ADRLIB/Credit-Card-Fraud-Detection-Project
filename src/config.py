"""Project-wide paths and settings."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
SQL_DIR = ROOT_DIR / "sql"
TABLEAU_DIR = REPORTS_DIR / "tableau"

DEFAULT_DATA_PATH = DATA_DIR / "creditcard.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample_creditcard.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
DEFAULT_DB_PATH = DATA_DIR / "fraud.db"

TARGET = "Class"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]

RANDOM_STATE = 42
# Data is split into train / validation / test.
# Validation is used to pick the decision threshold; test is only used for the final score.
TEST_SIZE = 0.2
VAL_SIZE = 0.2
