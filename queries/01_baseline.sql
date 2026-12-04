-- Baseline check from AGENTS.md: 16,827 completed trips, mean fare $35.93, SD $26.44.
-- Result: 16827 | 35.93 | variance 699.15 (SD = sqrt(699.15) = 26.44)
SELECT
    COUNT(*)                     AS completed_trips,
    ROUND(AVG(total_fare), 2)    AS mean_fare,
    SUM((total_fare - (SELECT AVG(total_fare) FROM trips WHERE status = 'completed'))
      * (total_fare - (SELECT AVG(total_fare) FROM trips WHERE status = 'completed')))
      / (COUNT(*) - 1)           AS fare_variance
FROM trips
WHERE status = 'completed';
