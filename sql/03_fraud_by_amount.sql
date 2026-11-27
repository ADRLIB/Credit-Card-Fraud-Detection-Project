-- Fraud rate by transaction amount band.
-- fraud_amount shows where the money is lost; fraud_rate shows where fraud is most likely.
-- They often point at different bands, and a bank needs both.
SELECT
    'amount_band'                                        AS dimension,
    amount_band                                          AS bucket,
    amount_band_order                                    AS sort_order,
    COUNT(*)                                             AS transactions,
    SUM(is_fraud)                                        AS frauds,
    ROUND(AVG(is_fraud), 6)                              AS fraud_rate,
    ROUND(SUM(is_fraud * amount), 2)                     AS fraud_amount,
    ROUND(1.0 * SUM(is_fraud) / (SELECT frauds FROM overall), 4) AS share_of_all_fraud,
    ROUND(AVG(is_fraud) / (SELECT rate FROM overall), 3) AS lift
FROM tx
GROUP BY amount_band, amount_band_order
ORDER BY sort_order;
