# Credit Card Fraud Detection

A machine learning project that predicts whether a credit card transaction is fraudulent,
trained on the public [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Quick start

Run everything (setup, training, scoring, SQL analysis) with one command:

```bash
./run.sh                              # uses data/creditcard.csv
./run.sh data/sample_creditcard.csv   # or another CSV with the same columns
```

Or run each step yourself:

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the data: download creditcard.csv from the Kaggle link above into data/
#    (or: kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip)
#    No data yet? Generate a synthetic sample instead (results on it are meaningless):
python -m src.make_sample_data

# 3. Train (use --data data/sample_creditcard.csv if you're using the sample)
python -m src.train --compare

# 4. Score transactions with the saved model
python -m src.predict --input data/creditcard.csv --output reports/predictions.csv

# 5. Fraud rates by hour and amount (see "SQL analysis" below)
python -m src.sql_analysis --data data/creditcard.csv

# 6. Build the results dashboard, then open reports/dashboard.html in a browser
python -m src.dashboard
```

Training prints metrics, saves the best model to `models/fraud_model.joblib`, and writes
the results for each model to `reports/metrics.json`. The dashboard charts those results
and the SQL analysis in one self-contained HTML file that works offline.

## Project layout

```
├── data/                  # Dataset goes here (git-ignored; too big for GitHub)
├── models/                # Trained models (git-ignored)
├── reports/               # Metrics and predictions (git-ignored)
├── src/
│   ├── config.py          # Paths, column names, settings
│   ├── data.py            # Load CSV; stratified train/validation/test split
│   ├── models.py          # Logistic regression, random forest, gradient boosting
│   ├── evaluate.py        # Metrics, threshold tuning
│   ├── train.py           # CLI: train, evaluate, save
│   ├── predict.py         # CLI: score new transactions
│   ├── sql_analysis.py    # CLI: load into SQLite, run sql/, write Tableau CSVs
│   ├── dashboard.py       # CLI: chart all results into reports/dashboard.html
│   └── make_sample_data.py# Synthetic data for trying the pipeline
└── sql/                   # Fraud-rate queries (hour, amount, merchant)
```

## What you need to know

### 1. The data is extremely imbalanced
Only **492 of 284,807** transactions (0.17%) are fraud. That one fact drives most of the
design decisions:

- **Accuracy is misleading.** A model that always says "not fraud" scores 99.83% accuracy
  and catches zero fraud. This project reports precision, recall, F1 and **PR-AUC** instead.
- **Class weights.** Each model is told to count fraud cases much more heavily
  (`class_weight="balanced"`), so it can't just ignore them.
- **Stratified splits.** Train, validation and test sets each keep the same fraud rate.

### 2. Precision vs. recall is a business trade-off
- **Recall**: what share of real frauds we catch. Missing fraud costs money.
- **Precision**: what share of flagged transactions are really fraud. False alarms annoy
  customers whose cards get blocked.

A model outputs a fraud *probability*; the **threshold** decides where to draw the line.
This project picks the threshold that maximizes F1 on the validation set. A real bank might
choose a lower threshold (catch more fraud, accept more false alarms).

### 3. Avoid data leakage
Leakage is when information from the test set sneaks into training, which makes results look
better than they will be in real use. Here:

- Scaling is fit inside a scikit-learn `Pipeline`, so it only learns from training data.
- The threshold is chosen on the **validation** set; the **test** set is used once, for the
  final score.
- If you add oversampling (e.g. SMOTE), apply it to the training set only, never before splitting.

### 4. The features are anonymized
`V1`–`V28` are PCA components; the original features (merchant, location, etc.) are hidden
for privacy. So there is little room for hand-made features. `Time` and `Amount` are the only
raw columns.

### 5. Tools used
- **pandas**: load and manipulate tables of data
- **scikit-learn**: models, pipelines, metrics
- **joblib**: save and load trained models
- **SQLite** + **scipy**: fraud-rate queries and the chi-square check

## Results

Run `python -m src.train --compare` on the real dataset and record your numbers here.

| Model               | PR-AUC | ROC-AUC | Precision | Recall |
|---------------------|--------|---------|-----------|--------|
| Logistic regression |    0.718    |     9726    |     80.0%      |    81.6%    |
| Random forest       |   0.852     |     0.962    |     89.0%      |   82.7%     |
| Gradient boosting   |    0.740    |     0.9531    |     83.0%      |    79.6%    |

## Fraud-rate analysis in SQL and the Tableau dashboard

Separately from the model, `src/sql_analysis.py` loads the CSV into a SQLite database
(`data/fraud.db`) and runs the queries in `sql/` to get fraud rates by **hour of day**,
**amount band** and **merchant type**. A chi-square test then checks whether each pattern is
real or could be chance.

```bash
python -m src.sql_analysis --data data/sample_creditcard.csv
```

Output goes to `reports/tableau/`: `fraud_rates.csv` (one row per hour, amount band or
merchant, with its fraud rate and `lift` vs. average) and `pattern_tests.csv` (whether each
pattern is real). Both load straight into Tableau Public as text-file data sources.

The Kaggle data has no merchant column, so the merchant breakdown only runs on data that
has a `merchant_category` column. The synthetic sample includes a random one for demo purposes.

## Ideas for next steps

1. **Explore the data** in a Jupyter notebook: class balance, `Amount` distribution for
   fraud vs. legit, fraud by hour of day.
2. **Try resampling** with [imbalanced-learn](https://imbalanced-learn.org) (SMOTE,
   undersampling) and compare against class weights.
3. **Try XGBoost or LightGBM**, which often do well on this dataset.
4. **Tune hyperparameters** with `RandomizedSearchCV` using `scoring="average_precision"`.
5. **Use a time-based split** (train on earlier transactions, test on later ones), which is
   closer to how a real fraud system is used.
6. **Pick a threshold by cost**, e.g. assume a missed fraud costs $100 and a false alarm $5.
7. **Explain predictions** with [SHAP](https://shap.readthedocs.io).
8. **Serve the model** with a small FastAPI or Streamlit app.


## Credits

**Dataset:** by the Machine Learning Group, Université Libre de Bruxelles (ULB), via Kaggle.
It is not included in this repository; download it yourself (link at the top).

**Learning resources** that helped shape this project:

- [Credit Card Fraud Detection using ML (Python) | Random Forest](https://www.youtube.com/watch?v=oKgPU8CDON4),
  a video by [Karina Data Scientist](https://www.youtube.com/@karinadatascientist).
- [fraud detection.ipynb](https://github.com/roh2020/Machine-learning-projects/blob/master/fraud%20detection.ipynb),
  a notebook by [roh2020](https://github.com/roh2020) that explores the same Kaggle dataset.

**Built with [Claude Code](https://claude.com/claude-code):**

- The results dashboard: `src/dashboard.py`, which generates `reports/dashboard.html`.
- The synthetic sample data generator: `src/make_sample_data.py`.
- The one-command pipeline script: `run.sh`.
- Optimizations and fixes across the pipeline, such as the SQL analysis fix for data
  without a merchant column.
- Expanding on future work ideas. 
