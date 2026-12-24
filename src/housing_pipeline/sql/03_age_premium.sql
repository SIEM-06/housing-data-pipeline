-- Mart: age_premium
-- Grain: one row per building-age band.
-- Question: what does a newer building add, compared with flats in the same neighbourhood?
-- Comparing with the neighbourhood removes "new buildings are in dearer places".
WITH scored AS (
    SELECT
        CASE
            WHEN building_age = 0   THEN '0 (new)'
            WHEN building_age <= 5  THEN '1-5'
            WHEN building_age <= 10 THEN '6-10'
            WHEN building_age <= 20 THEN '11-20'
            WHEN building_age <= 30 THEN '21-30'
            ELSE 'over 30'
        END                                                                 AS age_band,
        building_age,
        price_per_sqm,
        price_per_sqm / MEDIAN(price_per_sqm) OVER hood                     AS ratio,
        COUNT(*) OVER hood                                                  AS hood_listings
    FROM clean_listings
    WINDOW hood AS (PARTITION BY district, neighborhood)
)
SELECT
    age_band,
    COUNT(*)                                              AS listings,
    COUNT(*) * 1.0 / SUM(COUNT(*)) OVER ()                AS share_of_listings,
    MEDIAN(price_per_sqm)                                 AS median_price_per_sqm,
    MEDIAN(ratio)                                         AS ratio_to_neighbourhood,
    MIN(building_age)                                     AS youngest
FROM scored
WHERE hood_listings >= getvariable('min_listings')
GROUP BY age_band
ORDER BY youngest
