-- Mart: bargain_listings
-- Grain: one row per listing that asks far less than its neighbourhood's usual level.
-- Question: which listings deserve a second look?
-- Basements are left out: they are cheap for a reason everyone knows.
SELECT
    c.listing_id,
    c.district,
    c.neighborhood,
    n.listings                                            AS neighbourhood_listings,
    c.price,
    c.net_sqm,
    c.layout,
    c.building_age,
    c.deed,
    c.price_per_sqm,
    n.median_price_per_sqm                                AS neighbourhood_median_per_sqm,
    c.price_per_sqm / n.median_price_per_sqm              AS ratio_to_neighbourhood
FROM clean_listings AS c
JOIN neighbourhood_price_per_sqm AS n USING (district, neighborhood)
WHERE n.enough_listings
  AND COALESCE(c.floor, 0) >= 0
  AND c.price_per_sqm <= getvariable('bargain_ratio') * n.median_price_per_sqm
ORDER BY ratio_to_neighbourhood, c.listing_id
