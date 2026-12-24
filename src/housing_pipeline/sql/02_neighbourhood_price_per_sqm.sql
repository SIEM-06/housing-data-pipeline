-- Mart: neighbourhood_price_per_sqm
-- Grain: one row per district + neighbourhood (mahalle); names repeat across districts.
-- Question: how far apart are the neighbourhoods of one district?
-- JOIN to the district mart and a rank within each district.
WITH grouped AS (
    SELECT
        district,
        neighborhood,
        COUNT(*)                  AS listings,
        MEDIAN(price)             AS median_price,
        MEDIAN(price_per_sqm)     AS median_price_per_sqm
    FROM clean_listings
    GROUP BY district, neighborhood
)
SELECT
    g.district,
    g.neighborhood,
    g.listings,
    g.median_price,
    g.median_price_per_sqm,
    g.median_price_per_sqm / d.median_price_per_sqm       AS ratio_to_district,
    g.listings >= getvariable('min_listings')             AS enough_listings,
    ROW_NUMBER() OVER (
        PARTITION BY g.district
        ORDER BY g.median_price_per_sqm DESC, g.neighborhood
    )                                                     AS rank_in_district
FROM grouped AS g
JOIN district_price_per_sqm AS d USING (district)
ORDER BY g.district, rank_in_district
