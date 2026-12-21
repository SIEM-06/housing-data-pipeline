-- Mart: zipcode_price_per_sqm
-- Grain: one row per zipcode.
-- Question: where is a square metre of living space most expensive?
-- GROUP BY aggregation plus a window function (RANK) over the aggregated rows.
SELECT
    zipcode,
    COUNT(*)                                              AS sales,
    MEDIAN(price)                                         AS median_price,
    MEDIAN(price_per_sqm)                                 AS median_price_per_sqm,
    SUM(price) / SUM(sqm_living)                          AS avg_price_per_sqm,   -- area-weighted
    AVG(sqm_living)                                       AS avg_sqm_living,
    AVG(lat)                                              AS centroid_lat,
    AVG(long)                                             AS centroid_long,
    AVG(CAST(waterfront AS DOUBLE))                       AS waterfront_share,
    RANK() OVER (ORDER BY MEDIAN(price_per_sqm) DESC)     AS price_per_sqm_rank
FROM clean_sales
GROUP BY zipcode
ORDER BY price_per_sqm_rank, zipcode
