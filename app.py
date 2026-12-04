"""BUS 310 RideShare dashboard: do airport trips earn more per km?

Reads the result files that analysis/analysis.py writes to data/.
Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airport Trips: Do They Earn More per km?", layout="wide")

DATA = Path(__file__).parent / "data"
AIRPORT, OTHER = "#3b6fd4", "#d98a2b"


@st.cache_data
def load(name: str) -> pd.DataFrame:
    rows = json.loads((DATA / f"{name}.json").read_text())
    if isinstance(rows, dict):          # older output format: {"rows": [...], "meta": [...]}
        rows = rows["rows"]
    return pd.DataFrame(rows)


groups = load("groups").set_index("group")
tests = load("tests").set_index("id")
pricing = load("pricing").set_index("term")
by_distance = load("by_distance")
by_city = load("by_city")
cancels = load("cancels").set_index("group")
model = load("model").set_index("model")

usd = lambda v: f"${v:,.2f}"
usds = lambda v: f"{'+' if v >= 0 else '−'}${abs(v):,.2f}"
pct = lambda v: f"{v:.1%}"
md = lambda s: s.replace("$", r"\$")   # stop Streamlit reading $...$ as a math formula

A, N = groups.loc["Airport"], groups.loc["Non-airport"]
central, b1_reg, b1_band, b3, b4, b5 = (tests.loc[i] for i in ["central", "b1_reg", "b1_band", "b3", "b4", "b5"])
full_model = model.loc["Airport + distance + surge + city"]
ca, cn = cancels.loc["Airport"], cancels.loc["Non-airport"]

# ---------------------------------------------------------------- header
st.caption(md("BUS 310 Final Project · RideShare Analytics · Airport trip economics"))
st.title("Do airport trips earn more per km than regular trips?")
st.write(
    md("Completed trips, Jan 2022 – Jun 2024, across New York, Chicago, Los Angeles and Houston. "
    "An airport trip is any trip that starts or ends in an airport zone. "
    "Fare per km is the total fare divided by trip distance.")
)
st.warning(
    md(f"**Answer: No.** Airport trips earn **{usd(A.fare_per_km)}** per km vs **{usd(N.fare_per_km)}** for other trips. "
    "But the gap comes from **trip length, not the airport**: every fare uses the same price formula, "
    "and at the same distance airport trips earn about the same per km.")
)

k = st.columns(5)
k[0].metric("Fare per km, airport", usd(A.fare_per_km), f"vs {usd(N.fare_per_km)} non-airport", delta_color="off")
k[1].metric("Raw gap per km", usds(central["diff"]), f"95% CI {usds(central.ci_lo)} to {usds(central.ci_hi)}", delta_color="off")
k[2].metric("Gap at same distance (15–40 km)", usds(b1_band["diff"]), f"95% CI {usds(b1_band.ci_lo)} to {usds(b1_band.ci_hi)}", delta_color="off")
k[3].metric("Fare per minute, airport", usd(A.fare_per_min), f"vs {usd(N.fare_per_min)} non-airport", delta_color="off")
k[4].metric("Driver cancellation rate, airport", pct(ca.driver_rate), f"vs {pct(cn.driver_rate)} non-airport", delta_color="off")

# ---------------------------------------------------------------- pricing formula
st.header("Why: one price formula for every trip")
st.subheader(
    md(f"${pricing.loc['Intercept'].coef:.2f} flat fee + ${pricing.loc['distance_km'].coef:.2f} per km "
    f"+ ${pricing.loc['duration_mins'].coef:.2f} per minute, × surge")
)
st.write(
    md(f"A regression of base fare on distance, minutes and an airport flag fits every trip exactly "
    f"(R² = {pricing.loc['r2'].coef:.3f}). The airport adjustment is ${pricing.loc['airport'].coef:.2f} "
    f"(p = {pricing.loc['airport'].p_label}): there is no airport rule. The flat fee is spread over more kilometres "
    f"on a long trip, so **every** long trip earns less per km, and airport trips are long "
    f"({A.avg_km:.1f} km on average vs {N.avg_km:.1f} km).")
)
st.dataframe(
    pd.DataFrame({
        "Trips": groups.trips.map("{:,}".format),
        "Avg fare": groups.avg_fare.map(usd),
        "Avg km": groups.avg_km.map("{:.1f}".format),
        "Avg minutes": groups.avg_min.map("{:.0f}".format),
        "Fare / km": groups.fare_per_km.map(usd),
        "Fare / min": groups.fare_per_min.map(usd),
        "Surge share": groups.surge_share.map(pct),
    }).rename_axis("Trip type"),
    use_container_width=True,
)

# ---------------------------------------------------------------- branch 1
st.header("Branch 1 · At the same distance, airport trips earn about the same per km")
st.caption(md("Trip length · linear regression + t-test"))
st.write(
    md(f"Fare per km falls as trips get longer, for both kinds of trip. There are no airport trips under 15 km, "
    f"so the raw average compares long airport trips with many short city trips. Holding distance fixed in a "
    f"regression, the airport effect is **{usds(b1_reg['diff'])}** per km (p = {b1_reg.p_label}). Comparing only "
    f"15–40 km trips: **{usd(b1_band.airport)}** vs **{usd(b1_band.other)}** per km. Statistically detectable with "
    f"this many trips, but only a few cents.")
)
dist_long = by_distance.melt(id_vars="band", value_vars=["airport_fpk", "other_fpk"],
                             var_name="type", value_name="fare_per_km").dropna()
dist_long["type"] = dist_long["type"].map({"airport_fpk": "Airport", "other_fpk": "Non-airport"})
st.altair_chart(
    alt.Chart(dist_long).mark_bar(cornerRadius=2).encode(
        x=alt.X("band:N", sort=list(by_distance.band), title="Trip distance (km)", axis=alt.Axis(labelAngle=0)),
        xOffset="type:N",
        y=alt.Y("fare_per_km:Q", title="Average fare per km ($)", axis=alt.Axis(format="$.2f")),
        color=alt.Color("type:N", scale=alt.Scale(domain=["Airport", "Non-airport"], range=[AIRPORT, OTHER]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("band:N", title="Distance (km)"), alt.Tooltip("type:N", title="Trip type"),
                 alt.Tooltip("fare_per_km:Q", title="Fare per km", format="$.2f")],
    ).properties(height=320),
    use_container_width=True,
)

# ---------------------------------------------------------------- branch 2
ny = by_city.set_index("city").loc["New York"]
st.header("Branch 2 · The raw gap shows up in every city but vanishes at the same distance")
st.caption(md("Cities · t-test in each city"))
st.write(
    md(f"New York has the biggest raw gap (**{usds(ny.raw_diff)}** per km), but for 15–40 km trips it is "
    f"**{usds(ny.matched_diff)}** (p = {ny.matched_p_label}). None of the four same-distance gaps is statistically "
    f"significant. Lines show 95% confidence intervals; a line crossing zero means no clear difference.")
)
city_long = pd.concat([
    by_city.assign(series="All trips (raw gap)", diff=by_city.raw_diff, lo=by_city.raw_lo, hi=by_city.raw_hi, p=by_city.raw_p_label),
    by_city.assign(series="Same distance, 15–40 km", diff=by_city.matched_diff, lo=by_city.matched_lo, hi=by_city.matched_hi, p=by_city.matched_p_label),
])[["city", "series", "diff", "lo", "hi", "p"]]
color = alt.Color("series:N", scale=alt.Scale(domain=["All trips (raw gap)", "Same distance, 15–40 km"],
                                              range=["#b4b0a6", AIRPORT]), legend=alt.Legend(title=None, orient="top"))
base = alt.Chart(city_long).encode(y=alt.Y("city:N", title=None), yOffset="series:N", color=color,
                                   tooltip=["city", "series", alt.Tooltip("diff:Q", format="+$.2f", title="Gap ($/km)"),
                                            alt.Tooltip("lo:Q", format="+$.2f", title="CI low"),
                                            alt.Tooltip("hi:Q", format="+$.2f", title="CI high"),
                                            alt.Tooltip("p:N", title="p")])
zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#8a867c", strokeWidth=1.5).encode(x="x:Q")
st.altair_chart(
    (base.mark_rule(strokeWidth=3).encode(x=alt.X("lo:Q", title="Airport minus other, $ per km", axis=alt.Axis(format="+$.2f")), x2="hi:Q")
     + base.mark_point(filled=True, size=80).encode(x="diff:Q") + zero).properties(height=300),
    use_container_width=True,
)
st.dataframe(
    pd.DataFrame({
        "City": by_city.city,
        "Airport $/km": by_city.airport_fpk.map(usd),
        "Other $/km": by_city.other_fpk.map(usd),
        "Raw gap": by_city.raw_diff.map(usds),
        "p (raw)": by_city.raw_p_label,
        "Gap, 15–40 km": by_city.matched_diff.map(usds),
        "p (15–40 km)": by_city.matched_p_label,
    }),
    hide_index=True, use_container_width=True,
)

# ---------------------------------------------------------------- branches 3 & 4
c3, c4 = st.columns(2)
with c3:
    st.header("Branch 3 · Airport trips do earn less per minute")
    st.caption(md("Driver time · two-sample t-test"))
    st.write(
        md(f"Airport trips bring in **{usd(b3.airport)}** per minute vs **{usd(b3.other)}** for other trips, a gap of "
        f"**{usds(b3['diff'])}** (95% CI {usds(b3.ci_lo)} to {usds(b3.ci_hi)}, p {b3.p_label}).")
    )
    st.write(md(f"**They take {A.avg_min:.0f} minutes on average vs {N.avg_min:.0f}, so this is the cost drivers actually feel.**"))
with c4:
    st.header("Branch 4 · Surge pricing does not explain the gap")
    st.caption(md("Surge · linear regression"))
    st.write(
        md(f"Surge applies to **{pct(A.surge_share)}** of airport trips and **{pct(N.surge_share)}** of other trips. "
        f"With surge held fixed, the airport gap is still **{usds(b4['diff'])}** per km (p {b4.p_label}).")
    )
    st.write(md(f"**Each +1.0× of surge adds {usd(b4.surge_coef)} per km for any trip.**"))

# ---------------------------------------------------------------- branch 5
st.header("Branch 5 · Drivers are not avoiding airport trips")
st.caption(md("Driver cancellations · chi-square test"))
st.write(
    md(f"Drivers cancel **{pct(ca.driver_rate)}** of airport requests vs **{pct(cn.driver_rate)}** of others: slightly "
    f"**fewer** (chi-square = {b5.stat:.2f}, p = {b5.p_label}). Rider cancellations look the same for both.")
)
cancel_long = pd.concat([
    cancels.reset_index().assign(kind="Cancelled by driver", rate=cancels.driver_rate.values, n=cancels.driver_cancels.values),
    cancels.reset_index().assign(kind="Cancelled by rider", rate=cancels.rider_rate.values, n=cancels.rider_cancels.values),
])[["group", "kind", "rate", "n", "requests"]]
st.altair_chart(
    alt.Chart(cancel_long).mark_bar(cornerRadius=2).encode(
        y=alt.Y("kind:N", title=None), yOffset="group:N",
        x=alt.X("rate:Q", title="Share of requests", axis=alt.Axis(format=".0%")),
        color=alt.Color("group:N", scale=alt.Scale(domain=["Airport", "Non-airport"], range=[AIRPORT, OTHER]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("group:N", title="Trip type"), alt.Tooltip("kind:N", title=""),
                 alt.Tooltip("rate:Q", format=".1%", title="Rate"), alt.Tooltip("n:Q", format=",", title="Cancellations"),
                 alt.Tooltip("requests:Q", format=",", title="Requests")],
    ).properties(height=200),
    use_container_width=True,
)

# ---------------------------------------------------------------- model
st.header("Predictive model · Distance and surge predict fare per km; the airport flag adds nothing")
st.caption(md("Target: fare per km · linear regression"))
st.write(
    md(f"Predictors are all known at booking: airport (yes/no), distance, surge multiplier and city. Trained on 80% of "
    f"trips and scored on the other 20%. Adding distance, surge and city cuts the held-out error from "
    f"**{usd(model.loc['Airport only'].holdout_rmse)}** to **{usd(full_model.holdout_rmse)}** per km, and the airport "
    f"effect drops to **{usds(full_model.airport_coef)}** (p = {full_model.airport_p_label}).")
)
st.dataframe(
    pd.DataFrame({
        "R²": model.r2.map("{:.2f}".format),
        "Held-out RMSE ($/km)": model.holdout_rmse.map(usd),
        "Airport effect ($/km)": model.airport_coef.map(usds),
        "p": model.airport_p_label,
    }).rename_axis("Model"),
    use_container_width=True,
)

# ---------------------------------------------------------------- recommendations
st.header("Recommendations")
st.write(
    md("The decision was whether to raise airport fares or pay drivers an airport bonus. The data supports neither as "
    "stated. The real issue is how long trips pay for a driver's time.")
)
r = st.columns(4)
airport_30_40 = by_distance.set_index("band").loc["30–40"].airport_fpk
r[0].error(md(f"**1. Don't add an airport surcharge**\n\nThere's no airport rule in pricing, and at the same distance airport "
           f"trips already earn {usds(b1_band['diff'])} per km vs other trips. A surcharge would raise riders' prices to "
           f"fix a gap that isn't about airports."))
r[1].error(md(f"**2. Don't pay a blanket airport bonus**\n\nDrivers cancel airport requests less often "
           f"({pct(ca.driver_rate)} vs {pct(cn.driver_rate)}), so there's no sign of avoidance for a bonus to fix."))
r[2].success(md(f"**3. Pay long trips better for time**\n\nAirport trips earn {usds(b3['diff'])} per minute less, and per-km "
             f"pay keeps falling past 25 km (airport 30–40 km trips: {usd(airport_30_40)}/km). Test a small long-trip fee "
             f"or higher per-minute rate for *all* trips over 30 km, not just airports."))
r[3].success(md(f"**4. Pilot it, then measure**\n\nRun the change for 8 weeks in New York (largest raw gap, "
             f"{usds(ny.raw_diff)}/km) and compare with a similar city. Track driver earnings per hour on 25+ km trips, "
             f"driver cancellation rate on long trips, and rider bookings and cancellations. A controlled pilot tests "
             f"cause, not just association."))
st.caption(
    md("Stewardship lens: paying drivers fairly for their time honors the principle that “the worker deserves his wages” "
    "(Luke 10:7), and keeping one consistent, transparent price formula for every rider reflects honest dealing "
    "(Proverbs 11:1).")
)

# ---------------------------------------------------------------- all tests
st.header("All tests at a glance")
st.caption(md("Differences are airport minus non-airport. CI = 95% confidence interval."))
fmt = lambda v, unit: "—" if pd.isna(v) else (f"{v:+.2%}" if unit == "share of requests" else usds(v))
t = tests.reset_index()
st.dataframe(
    pd.DataFrame({
        "Branch": t.branch, "Question": t.question, "Test": t.test,
        "Difference": [fmt(v, u) for v, u in zip(t["diff"], t.unit)],
        "CI low": [fmt(v, u) for v, u in zip(t.ci_lo, t.unit)],
        "CI high": [fmt(v, u) for v, u in zip(t.ci_hi, t.unit)],
        "p": t.p_label,
    }),
    hide_index=True, use_container_width=True,
)

with st.expander("Method and limitations"):
    st.markdown("""
- Completed trips only (16,827 of 20,000; cancelled and in-progress trips removed). Branch 5 uses all completed and cancelled requests (19,793).
- Airport trip = pickup or drop-off in one of the 7 airport zones. Fare per km = total fare ÷ distance; fare per minute = total fare ÷ trip minutes.
- This is every trip in the database, not a random sample, and Jan 2022 – Jun 2024 may not be typical. Results are associations; the pilot in recommendation 4 is how to test cause.
- With thousands of trips, tiny gaps (a few cents per km) can be statistically significant without mattering to the business.
- Fare per km falls in a curve as distance grows, which a straight-line regression simplifies; the 15–40 km comparison avoids that problem.
- The data has no record of the empty drive back from the airport or of the driver's share of the fare, both of which would affect driver earnings.
- SQL in `queries/`, analysis in `analysis/analysis.py`, results in `data/`.
""")
