-- Mart: layout_price
-- Grain: one row per layout ("2+1" = two bedrooms and a living room).
-- Question: what does each layout cost, and which is cheapest per square metre?
SELECT
    layout,
    COUNT(*)                                              AS listings,
    COUNT(*) * 1.0 / SUM(COUNT(*)) OVER ()                AS share_of_listings,
    AVG(net_sqm)                                          AS avg_net_sqm,
    MEDIAN(price)                                         AS median_price,
    MEDIAN(price_per_sqm)                                 AS median_price_per_sqm
FROM clean_listings
GROUP BY layout
HAVING COUNT(*) >= getvariable('min_listings')
ORDER BY listings DESC, layout
