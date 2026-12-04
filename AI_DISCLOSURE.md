# AI Disclosure

- **AI tool used:** Claude (Anthropic): the Claude app and Claude Code.
- **Summary of prompts:** Asked Claude to analyze whether airport trips earn more per km than regular trips using the course RideShare database, to test the explanations (trip length, city, driver time, surge, driver cancellations), build a predictive model, and present the results with recommendations as a dashboard; then to move the analysis into this repository in the course template's layout.
- **Parts of the work the AI built:**
  - SQL queries in `queries/` (baseline check, trips with zones, cancellations, airport split check)
  - `analysis/analysis.py`: all t-tests, the chi-square test, the regressions and the predictive model
  - Result files in `data/`
  - `app.py`: the Streamlit dashboard, its charts and the written findings and recommendations
  - The filled-in `README.md` and `AGENTS.md`
