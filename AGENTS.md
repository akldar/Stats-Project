# Project
BUS 310 RideShare analysis. Question: do airport trips earn more per km than regular trips?
Segment: completed trips; airport trip = pickup or drop-off in a location with zone_type = 'airport'.

# Rules
- The database is read-only. Never try to change it.
- Save every SQL query I rely on as a .sql file in queries/.
- Run t-tests, chi-squared and regression in Python (analysis/), not in SQL.
- After every filter or join, report n and how many rows were dropped.
- Before new work, reproduce the baseline: 16,827 completed trips, mean fare $35.93, SD $26.44.
- Never write passwords or keys into files.
- Keep requirements.txt and README.md up to date.

# Commands
- Install: pip install -r requirements.txt
- Dashboard: streamlit run app.py