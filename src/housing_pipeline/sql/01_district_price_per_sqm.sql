-- Mart: district_price_per_sqm
-- Grain: one row per district (ilçe).
-- Question: where is a square metre most expensive?
-- GROUP BY aggregation plus a window function (RANK) over the aggregated rows.
SELECT
    district,
    COUNT(*)                                              AS listings,
    COUNT(DISTINCT neighborhood)                          AS neighbourhoods,
    MEDIAN(price)                                         AS median_price,
    MEDIAN(price_per_sqm)                                 AS median_price_per_sqm,
    SUM(price) / SUM(net_sqm)                             AS avg_price_per_sqm,   -- area-weighted
    AVG(net_sqm)                                          AS avg_net_sqm,
    MEDIAN(building_age)                                  AS median_building_age,
    RANK() OVER (ORDER BY MEDIAN(price_per_sqm) DESC)     AS price_per_sqm_rank
FROM clean_listings
GROUP BY district
ORDER BY price_per_sqm_rank, district
