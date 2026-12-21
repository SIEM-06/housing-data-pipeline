-- Mart: monthly_seasonality
-- Grain: one row per calendar month of sale.
-- Question: when do houses sell, and does the price level move over the year?
-- Time bucketing (DATE_TRUNC) plus LAG and a moving-average window.
WITH monthly AS (
    SELECT
        CAST(DATE_TRUNC('month', sale_date) AS DATE)  AS sale_month_start,
        COUNT(*)                                      AS sales,
        MEDIAN(price)                                 AS median_price,
        MEDIAN(price_per_sqm)                         AS median_price_per_sqm
    FROM clean_sales
    GROUP BY 1
)
SELECT
    sale_month_start,
    STRFTIME(sale_month_start, '%Y-%m')                               AS sale_month_label,
    sales,
    -- May 2014 and May 2015 are partial months in the source (the data starts
    -- on 2 May 2014 and ends on 27 May 2015), so share is the safer comparison.
    sales * 1.0 / SUM(sales) OVER ()                                  AS share_of_sales,
    median_price,
    median_price_per_sqm,
    median_price_per_sqm
        / LAG(median_price_per_sqm) OVER (ORDER BY sale_month_start) - 1
                                                                      AS price_per_sqm_change_mom,
    AVG(median_price_per_sqm) OVER (
        ORDER BY sale_month_start ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    )                                                                 AS price_per_sqm_3m_avg
FROM monthly
ORDER BY sale_month_start
