-- Mart: bargain_listings
-- Grain: one row per house that sold well below its neighbourhood's level.
-- Question: which sales were cheap for their zipcode without being wrecks?
-- Window functions partitioned by zipcode, a JOIN to the zipcode mart, and
-- config-driven thresholds: getvariable('bargain_ratio'), getvariable('min_zipcode_sales').
WITH scored AS (
    SELECT
        house_id,
        sale_date,
        zipcode,
        price,
        sqm_living,
        bedrooms,
        grade,
        condition,
        price_per_sqm,
        MEDIAN(price_per_sqm) OVER (PARTITION BY zipcode)  AS zipcode_median_price_per_sqm
    FROM clean_sales
)
SELECT
    s.house_id,
    s.sale_date,
    s.zipcode,
    z.sales                                                AS zipcode_sales,
    s.price,
    s.sqm_living,
    s.bedrooms,
    s.grade,
    s.condition,
    s.price_per_sqm,
    s.zipcode_median_price_per_sqm,
    s.price_per_sqm / s.zipcode_median_price_per_sqm       AS ratio_to_zipcode_median,
    ROW_NUMBER() OVER (
        PARTITION BY s.zipcode
        ORDER BY s.price_per_sqm / s.zipcode_median_price_per_sqm, s.house_id
    )                                                      AS rank_in_zipcode
FROM scored AS s
JOIN zipcode_price_per_sqm AS z USING (zipcode)
WHERE z.sales >= getvariable('min_zipcode_sales')
  AND s.condition >= 3            -- average condition or better
  AND s.grade >= 7                -- average build quality or better
  AND s.price_per_sqm <= getvariable('bargain_ratio') * s.zipcode_median_price_per_sqm
ORDER BY ratio_to_zipcode_median, s.house_id
