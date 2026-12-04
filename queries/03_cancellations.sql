-- Who cancelled each cancelled trip. Used by Branch 5 (driver cancellations).
--   2,966 rows: 897 cancelled by driver, 2,069 by rider.
-- Joined in Python to completed + cancelled requests (19,793 rows; 207 in-progress dropped):
--   6,763 airport requests, 13,030 non-airport requests.
SELECT trip_id, cancelled_by
FROM cancellations;
