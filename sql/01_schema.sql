-- Tables derived from the raw `transactions` table, which src/sql_analysis.py loads from the CSV.
--
-- hour_of_day: the Kaggle `Time` column is seconds since the first transaction, not a
-- clock time. We assume the data starts at midnight, which is the usual assumption for
-- this dataset but is not documented by the source.

-- Built once as tables (not views) so the rate queries don't recompute them per scan.
DROP TABLE IF EXISTS overall;
DROP TABLE IF EXISTS tx;

CREATE TABLE tx AS
SELECT
    hour_of_day,
    hour_of_day / 6 AS day_part_order,
    CASE hour_of_day / 6
        WHEN 0 THEN 'Night (00-06)'
        WHEN 1 THEN 'Morning (06-12)'
        WHEN 2 THEN 'Afternoon (12-18)'
        ELSE        'Evening (18-24)'
    END AS day_part,
    amount,
    amount_band_order,
    CASE amount_band_order
        WHEN 1 THEN 'Under 10'
        WHEN 2 THEN '10-50'
        WHEN 3 THEN '50-100'
        WHEN 4 THEN '100-250'
        WHEN 5 THEN '250-500'
        WHEN 6 THEN '500-1,000'
        ELSE        '1,000+'
    END AS amount_band,
    merchant_category,
    is_fraud
FROM (
    SELECT
        CAST(Time / 3600 AS INTEGER) % 24 AS hour_of_day,
        Amount AS amount,
        CASE
            WHEN Amount < 10   THEN 1
            WHEN Amount < 50   THEN 2
            WHEN Amount < 100  THEN 3
            WHEN Amount < 250  THEN 4
            WHEN Amount < 500  THEN 5
            WHEN Amount < 1000 THEN 6
            ELSE 7
        END AS amount_band_order,
        merchant_category,
        Class AS is_fraud
    FROM transactions
);

-- Whole-dataset baseline that every rate query compares against.
CREATE TABLE overall AS
SELECT AVG(is_fraud) AS rate, SUM(is_fraud) AS frauds FROM tx;
