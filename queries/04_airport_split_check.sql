-- Check of the airport / non-airport split for completed trips.
-- Result: Airport | 5808 | 1.975 $/km | 26.5 km ; Non-airport | 11019 | 2.4233 $/km | 13.55 km
SELECT CASE WHEN p.zone_type = 'airport' OR d.zone_type = 'airport' THEN 'Airport' ELSE 'Non-airport' END AS trip_type,
       COUNT(*)                                   AS trips,
       ROUND(AVG(t.total_fare / t.distance_km), 4) AS fare_per_km,
       ROUND(AVG(t.distance_km), 2)               AS avg_km
FROM trips t
JOIN locations p ON p.location_id = t.pickup_location_id
JOIN locations d ON d.location_id = t.dropoff_location_id
WHERE t.status = 'completed'
GROUP BY trip_type;
