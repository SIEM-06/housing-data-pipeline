-- Mart: grade_vs_price
-- Grain: one row per King County building grade (1-13).
-- Question: how much does each step in build quality add to the price?
SELECT
    grade,
    COUNT(*)                                                   AS sales,
    COUNT(*) * 1.0 / SUM(COUNT(*)) OVER ()                     AS share_of_sales,
    MEDIAN(price)                                              AS median_price,
    MEDIAN(price_per_sqm)                                      AS median_price_per_sqm,
    AVG(sqm_living)                                            AS avg_sqm_living,
    MEDIAN(price) / LAG(MEDIAN(price)) OVER (ORDER BY grade) - 1
                                                               AS median_price_step_vs_lower_grade
FROM clean_sales
GROUP BY grade
ORDER BY grade
