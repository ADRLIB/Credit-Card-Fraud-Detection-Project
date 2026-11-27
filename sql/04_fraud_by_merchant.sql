-- Fraud rate by merchant category, riskiest first.
-- Returns no rows when the data has no merchant info (the real Kaggle mlg-ulb file has none).
SELECT
    'merchant_category'                                  AS dimension,
    merchant_category                                    AS bucket,
    ROW_NUMBER() OVER (ORDER BY AVG(is_fraud) DESC, merchant_category) AS sort_order,
    COUNT(*)                                             AS transactions,
    SUM(is_fraud)                                        AS frauds,
    ROUND(AVG(is_fraud), 6)                              AS fraud_rate,
    ROUND(SUM(is_fraud * amount), 2)                     AS fraud_amount,
    ROUND(1.0 * SUM(is_fraud) / (SELECT frauds FROM overall), 4) AS share_of_all_fraud,
    ROUND(AVG(is_fraud) / (SELECT rate FROM overall), 3) AS lift
FROM tx
WHERE merchant_category IS NOT NULL
GROUP BY merchant_category
ORDER BY sort_order;
