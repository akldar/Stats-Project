# BUS 310 RideShare Final Project

**Business question:** Do airport trips earn more per km than regular trips, and should the company add an airport surcharge or pay drivers an airport bonus?  
**Segment:** Completed trips (16,827), Jan 2022 – Jun 2024, in New York, Chicago, Los Angeles and Houston. An *airport trip* starts or ends in one of the 7 airport zones (`locations.zone_type = 'airport'`): 5,808 airport vs 11,019 non-airport trips.  
**Live dashboard:** https://rideshare-airport-trips.streamlit.app

## How to re-run this project

1. Create and activate a Python 3.12 virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Mac / Linux:        source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the saved SQL queries in `queries/` against the course RideShare database (read-only). `01_baseline.sql` checks the baseline (16,827 trips, mean $35.93, SD $26.44).
4. Reproduce every test, model and `data/` output:
   ```bash
   python analysis/analysis.py rideshare.db data
   ```
5. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## Project layout

- `queries/` — every SQL query you relied on (one `.sql` file each)
- `analysis/` — Python scripts for statistical tests and models
- `data/` — small result files read by the dashboard
- `app.py` — Streamlit dashboard
- `AGENTS.md` — standing instructions for your AI coding tool
- `AI_DISCLOSURE.md` — AI tool used, prompt summary, and AI-built parts

## Findings

**Answer: No.** Airport trips earn less per km on average ($1.98 vs $2.42, p < 0.001), but only because they are longer. Every fare follows one formula ($2.50 flat + $1.10/km + $0.20/min, × surge; R² = 1.00; airport adjustment $0.00, p = 0.478), so the flat fee is spread over more km on long trips. At the same distance (15–40 km) the gap is just +$0.04/km.

| Branch | Question | Test | Result |
|---|---|---|---|
| Central | Do airport trips earn more per km? | Welch t-test | −$0.45/km (95% CI −$0.48 to −$0.41), p < 0.001 |
| 1. Trip length | Is there a gap once distance is held fixed? | Regression; t-test on 15–40 km trips | +$0.07/km (p = 0.007); +$0.04/km (p = 0.030) |
| 2. Cities | Same pattern in every city? | t-test per city | Raw gap in all four; none significant at 15–40 km |
| 3. Driver time | Do airport trips earn less per minute? | Welch t-test | −$0.17/min (95% CI −$0.19 to −$0.15), p < 0.001 |
| 4. Surge | Does surge explain the gap? | Regression | No: gap still −$0.44/km with surge held fixed |
| 5. Cancellations | Do drivers avoid airport trips? | Chi-square | 4.1% vs 4.8%, slightly fewer (p = 0.044) |
| Model | What predicts fare per km? | Regression, 80/20 split | Held-out RMSE $1.18 → $0.71; airport effect +$0.01 (p = 0.726) |

**Recommendations:** no airport surcharge; no blanket airport bonus; pay all long trips (over 30 km) better for time; pilot for 8 weeks in New York against a similar city, tracking driver earnings per hour, long-trip cancellations and rider bookings.