-- Every trip with its pickup and drop-off zone type and city.
-- Used by analysis/analysis.py (loaded into pandas, then filtered there).
--   trips: 20,000 rows  ->  after both joins: 20,000 rows (0 dropped)
--   completed only (done in Python): 16,827 rows (3,173 dropped: 2,966 cancelled, 207 in progress)
--   airport = pickup or drop-off zone_type = 'airport' (7 airport zones):
--     5,808 airport trips, 11,019 non-airport trips
SELECT t.*,
       p.zone_type AS pickup_zone,
       d.zone_type AS dropoff_zone,
       p.city
FROM trips t
JOIN locations p ON p.location_id = t.pickup_location_id
JOIN locations d ON d.location_id = t.dropoff_location_id;
