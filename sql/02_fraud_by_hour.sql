-- Fraud rate by hour of day.
-- lift = this hour's fraud rate / overall fraud rate (1.0 = average, 2.0 = twice as risky).
SELECT
    'hour_of_day'                                        AS dimension,
    printf('%02d:00', hour_of_day)                       AS bucket,
    hour_of_day                                          AS sort_order,
    COUNT(*)                                             AS transactions,
    SUM(is_fraud)                                        AS frauds,
    ROUND(AVG(is_fraud), 6)                              AS fraud_rate,
    ROUND(SUM(is_fraud * amount), 2)                     AS fraud_amount,
    ROUND(1.0 * SUM(is_fraud) / (SELECT frauds FROM overall), 4) AS share_of_all_fraud,
    ROUND(AVG(is_fraud) / (SELECT rate FROM overall), 3) AS lift
FROM tx
GROUP BY hour_of_day
ORDER BY sort_order;
