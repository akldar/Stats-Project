"""BUS 310 RideShare dashboard: do airport trips earn more per km?

The headline numbers come from data/ (written by analysis/analysis.py).
The "Explore" and "Predict" tabs recalculate from rideshare.db, opened read-only.
Run with:  streamlit run app.py
"""
import json
import sqlite3
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Do airport trips earn more per km?", layout="wide")

ROOT = Path(__file__).parent
DATA, DB = ROOT / "data", ROOT / "rideshare.db"
BLUE, BLUE_TEXT, GRAY, DARK_GRAY, LIGHT_GRAY, INK = "#3b6fd4", "#2f5fbf", "#b9b4a8", "#6b6860", "#dcd8ce", "#14213d"
CITIES = ["Chicago", "Houston", "Los Angeles", "New York"]


# ---------------------------------------------------------------- formatting (no false precision)
def usd(v):
    return "—" if v is None or pd.isna(v) else f"${v:,.2f}"


def usds(v):
    return "—" if v is None or pd.isna(v) else f"{'+' if v >= 0 else '−'}${abs(v):,.2f}"


def pct(v):
    return f"{v:.1%}"


def plab(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def md(s):
    """Escape $ so Streamlit doesn't read $...$ as a math formula."""
    return s.replace("$", r"\$")


# ---------------------------------------------------------------- data
@st.cache_data
def load(name):
    rows = json.loads((DATA / f"{name}.json").read_text())
    return pd.DataFrame(rows["rows"] if isinstance(rows, dict) else rows)


@st.cache_data
def load_trips():
    """Every trip with zone types and city, read-only. Same query as queries/02_trips_with_zones.sql."""
    if not DB.exists():
        return None
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    df = pd.read_sql("""
        SELECT t.*, p.zone_type AS pickup_zone, d.zone_type AS dropoff_zone, p.city
        FROM trips t
        JOIN locations p ON p.location_id = t.pickup_location_id
        JOIN locations d ON d.location_id = t.dropoff_location_id""", con)
    con.close()
    df["airport"] = ((df.pickup_zone == "airport") | (df.dropoff_zone == "airport")).astype(int)
    return df


@st.cache_resource
def fit_model(_t):
    """The same model as analysis/analysis.py section 7: trained on the same 80% of completed trips."""
    mask = np.random.default_rng(42).random(len(_t)) < 0.8
    return smf.ols("fare_per_km ~ airport + distance_km + surge_multiplier + C(city)", _t[mask]).fit()


def welch(a, b):
    d = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    return d, d - 1.96 * se, d + 1.96 * se, stats.ttest_ind(a, b, equal_var=False).pvalue


groups = load("groups").set_index("group")
tests = load("tests").set_index("id")
pricing = load("pricing").set_index("term")
by_distance = load("by_distance")
by_city = load("by_city")
cancels = load("cancels").set_index("group")
model = load("model").set_index("model")

A, N = groups.loc["Airport"], groups.loc["Non-airport"]
central, b1_reg, b1_band, b3, b4, b5 = (tests.loc[i] for i in ["central", "b1_reg", "b1_band", "b3", "b4", "b5"])
ca, cn = cancels.loc["Airport"], cancels.loc["Non-airport"]
full_model = model.loc["Airport + distance + surge + city"]
ny = by_city.set_index("city").loc["New York"]

alltrips = load_trips()
completed = None
if alltrips is not None:
    completed = alltrips[alltrips.status == "completed"].copy()
    completed["fare_per_km"] = completed.total_fare / completed.distance_km
    completed["fare_per_min"] = completed.total_fare / completed.duration_mins


def labeled_bars(df, x, y, color_field, colors, fmt, y_title, height=260, horizontal=False, sort=None, axis_fmt="$.2f"):
    """Bar chart that starts at zero, with each value written on its bar and no legend."""
    df = df.assign(_label=df[y].map(fmt))
    color = alt.Color(f"{color_field}:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=None)
    # Value labels: blue stays blue; every gray bar gets a readable dark-gray label.
    text_colors = [BLUE_TEXT if c == BLUE else DARK_GRAY for c in colors.values()]
    tcolor = alt.Color(f"{color_field}:N", scale=alt.Scale(domain=list(colors), range=text_colors), legend=None)
    value_axis = alt.Axis(format=axis_fmt, **({"tickMinStep": 0.01} if "%" in axis_fmt else {}))
    if horizontal:
        enc = dict(y=alt.Y(f"{x}:N", title=None, sort=sort, axis=alt.Axis(labelFontSize=13, labelLimit=300)),
                   x=alt.X(f"{y}:Q", title=y_title, scale=alt.Scale(zero=True), axis=value_axis))
        bars = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(**enc, color=color)
        text = alt.Chart(df).mark_text(align="left", dx=6, fontSize=14, fontWeight="bold").encode(**enc, text="_label:N", color=tcolor)
    else:
        enc = dict(x=alt.X(f"{x}:N", title=None, sort=sort, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                   y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=True), axis=value_axis))
        bars = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(**enc, color=color)
        text = alt.Chart(df).mark_text(dy=-10, fontSize=14, fontWeight="bold").encode(**enc, text="_label:N", color=tcolor)
    return (bars + text).resolve_scale(color="independent").properties(height=height)


# ================================================================ header: the answer in 5 seconds
st.caption("BUS 310 Final Project · RideShare Analytics · Completed trips, Jan 2022 – Jun 2024 · New York, Chicago, Los Angeles, Houston")
st.title("Airport trips earn less per km only because they’re longer")
st.info(md(
    f"**Answer: No, airport trips don’t earn more per km.** They earn **{usd(A.fare_per_km)}** per km vs "
    f"**{usd(N.fare_per_km)}** for other trips, but every fare uses the same price formula. At the same distance "
    f"(15–40 km) the gap is just **{usds(b1_band['diff'])}** per km. **Recommendation:** no airport surcharge or bonus; "
    f"pilot better pay for all long trips."
))

def kpi(col, label, value, note):
    """A number with its comparison underneath (st.metric's delta would add a misleading up/down arrow)."""
    with col.container(border=True):
        st.metric(label, value)
        st.caption(md(note))


k = st.columns(4)
kpi(k[0], "Fare per km, airport trips", usd(A.fare_per_km), f"vs {usd(N.fare_per_km)} for non-airport trips")
kpi(k[1], "Gap at the same distance (15–40 km)", f"{usds(b1_band['diff'])}/km",
    f"95% CI {usds(b1_band.ci_lo)} to {usds(b1_band.ci_hi)}: practically zero")
kpi(k[2], "Fare per minute, airport trips", usd(A.fare_per_min), f"vs {usd(N.fare_per_min)} for non-airport trips")
kpi(k[3], "Drivers cancel airport requests", pct(ca.driver_rate), f"vs {pct(cn.driver_rate)} of non-airport requests")

tabs = st.tabs(["Why: the price formula", "1 · Trip length", "2 · Cities", "3 · Driver time", "4 · Surge",
                "5 · Cancellations", "Prediction", "Explore the data", "Recommendations", "Method and data"])

# ================================================================ why
with tabs[0]:
    st.header("Every fare uses one formula, with no airport rule")
    st.subheader(md(f"${pricing.loc['Intercept'].coef:.2f} flat fee + ${pricing.loc['distance_km'].coef:.2f} per km + "
                    f"${pricing.loc['duration_mins'].coef:.2f} per minute, × surge"))
    st.write(md(
        f"A regression of base fare on distance, minutes and an airport flag fits every trip exactly (R² = "
        f"{pricing.loc['r2'].coef:.2f}). The airport adjustment is ${pricing.loc['airport'].coef:.2f} "
        f"(p = {pricing.loc['airport'].p:.2f}). The flat fee is spread over more km on a long trip, so **every** long trip "
        f"earns less per km, and airport trips are long: {A.avg_km:.1f} km on average vs {N.avg_km:.1f} km."
    ))
    st.markdown("##### Try it: what the formula pays per km")
    c1, c2, c3 = st.columns(3)
    km = c1.slider("Trip distance (km)", 1, 60, 25)
    mins = c2.slider("Trip time (minutes)", 2, 120, int(round(km * 1.7)))
    surge = c3.select_slider("Surge multiplier", options=[1.0, 1.25, 1.5, 1.75, 2.0], value=1.0)
    fare = (pricing.loc["Intercept"].coef + pricing.loc["distance_km"].coef * km + pricing.loc["duration_mins"].coef * mins) * surge
    f1, f2, f3 = st.columns(3)
    f1.metric("Fare", usd(fare))
    f2.metric("Per km", usd(fare / km))
    f3.metric("Per minute", usd(fare / mins))
    st.caption("The same formula applies whether or not the trip touches an airport. Slide the distance up and the pay per km falls.")
    st.dataframe(pd.DataFrame({
        "Trips": groups.trips.map("{:,}".format), "Avg fare": groups.avg_fare.map(usd),
        "Avg km": groups.avg_km.map("{:.1f}".format), "Avg minutes": groups.avg_min.map("{:.0f}".format),
        "Fare / km": groups.fare_per_km.map(usd), "Fare / min": groups.fare_per_min.map(usd),
        "Surge share": groups.surge_share.map(pct),
    }).rename_axis("Trip type"), use_container_width=True)

# ================================================================ branch 1
with tabs[1]:
    st.header("At the same distance, airport trips earn about the same per km")
    st.write(md(
        f"Fare per km falls as trips get longer, for both kinds of trip. There are no airport trips under 15 km, so the "
        f"raw average compares long airport trips with many short city trips. Holding distance fixed in a regression, "
        f"the airport effect is **{usds(b1_reg['diff'])}** per km (p = {plab(b1_reg.p)}). Comparing only 15–40 km trips: "
        f"**{usd(b1_band.airport)}** vs **{usd(b1_band.other)}** per km, statistically detectable with this many trips "
        f"but only a few cents."
    ))
    d = by_distance.melt(id_vars="band", value_vars=["airport_fpk", "other_fpk"], var_name="type", value_name="fpk").dropna()
    d["type"] = d["type"].map({"airport_fpk": "Airport", "other_fpk": "Non-airport"})
    d["_label"] = d.fpk.map(usd)
    order = list(by_distance.band)
    color = alt.Color("type:N", scale=alt.Scale(domain=["Airport", "Non-airport"], range=[BLUE, GRAY]), legend=None)
    tcolor = alt.Color("type:N", scale=alt.Scale(domain=["Airport", "Non-airport"], range=[BLUE_TEXT, DARK_GRAY]), legend=None)
    enc = dict(x=alt.X("band:N", sort=order, title="Trip distance (km)", axis=alt.Axis(labelAngle=0, labelFontSize=13)),
               xOffset=alt.XOffset("type:N", sort=["Airport", "Non-airport"]),
               y=alt.Y("fpk:Q", title="Average fare per km", scale=alt.Scale(zero=True), axis=alt.Axis(format="$.2f")))
    names = pd.DataFrame({"band": ["0–5", "15–20"], "type": ["Non-airport", "Airport"], "fpk": [3.5471, 2.1882]})
    chart = (
        alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(**enc, color=color,
            tooltip=[alt.Tooltip("band:N", title="Distance (km)"), alt.Tooltip("type:N", title="Trip type"),
                     alt.Tooltip("fpk:Q", title="Fare per km", format="$.2f")])
        + alt.Chart(d).mark_text(dy=-10, fontSize=13, fontWeight="bold").encode(**enc, text="_label:N", color=tcolor)
        + alt.Chart(names).mark_text(dy=-30, fontSize=14, fontWeight="bold").encode(**enc, text="type:N", color=tcolor)
    ).resolve_scale(color="independent").properties(height=380)
    st.altair_chart(chart, use_container_width=True)
    st.caption("Bands with fewer than 30 trips are left blank: there are no airport trips under 15 km.")

# ================================================================ branch 2
with tabs[2]:
    st.header("The raw gap shows up in every city, then vanishes at the same distance")
    st.write(md(
        f"New York has the biggest raw gap (**{usds(ny.raw_diff)}** per km), but for 15–40 km trips it is "
        f"**{usds(ny.matched_diff)}** (p = {ny.matched_p:.2f}). None of the four same-distance gaps is statistically "
        f"significant. Lines are 95% confidence intervals; a line crossing zero means no clear difference."
    ))
    city_order = list(by_city.sort_values("raw_diff").city)

    def ci_chart(prefix, color, title):
        df = by_city.assign(_label=[f"{usds(v)}  (p {plab(p)})" for v, p in zip(by_city[f"{prefix}_diff"], by_city[f"{prefix}_p"])])
        base = alt.Chart(df).encode(y=alt.Y("city:N", title=None, sort=city_order, axis=alt.Axis(labelFontSize=14)))
        x = alt.X(f"{prefix}_lo:Q", title="Airport minus other ($ per km)", scale=alt.Scale(domain=[-1.0, 0.75]), axis=alt.Axis(format="+$.2f"))
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK, strokeWidth=1.5).encode(x="x:Q")
        return (zero
                + base.mark_rule(strokeWidth=4, color=color).encode(x=x, x2=f"{prefix}_hi:Q")
                + base.mark_point(filled=True, size=140, color=color, opacity=1).encode(x=f"{prefix}_diff:Q")
                + base.mark_text(align="left", dx=8, fontSize=13, fontWeight="bold", color=INK).encode(x=f"{prefix}_hi:Q", text="_label:N")
                ).properties(title=title, height=260)

    c1, c2 = st.columns(2)
    c1.altair_chart(ci_chart("raw", DARK_GRAY, "All trips: airport trips earn less in every city"), use_container_width=True)
    c2.altair_chart(ci_chart("matched", BLUE, "Same distance (15–40 km): no clear gap anywhere"), use_container_width=True)

# ================================================================ branch 3
with tabs[3]:
    st.header("Airport trips do earn less per minute: that’s the cost drivers feel")
    st.write(md(
        f"Airport trips bring in **{usd(b3.airport)}** per minute vs **{usd(b3.other)}** for other trips, a gap of "
        f"**{usds(b3['diff'])}** (95% CI {usds(b3.ci_lo)} to {usds(b3.ci_hi)}, p {plab(b3.p)}). They take "
        f"{A.avg_min:.0f} minutes on average vs {N.avg_min:.0f}."
    ))
    c1, c2 = st.columns(2)
    per_min = pd.DataFrame({"type": ["Airport", "Non-airport"], "v": [b3.airport, b3.other]})
    c1.altair_chart(labeled_bars(per_min, "type", "v", "type", {"Airport": BLUE, "Non-airport": GRAY}, usd,
                                 "Average fare per minute").properties(title="Fare per minute"), use_container_width=True)
    minutes = pd.DataFrame({"type": ["Airport", "Non-airport"], "v": [A.avg_min, N.avg_min]})
    c2.altair_chart(labeled_bars(minutes, "type", "v", "type", {"Airport": BLUE, "Non-airport": GRAY}, lambda v: f"{v:.0f} min",
                                 "Average trip minutes", axis_fmt=".0f").properties(title="Trip length in minutes"), use_container_width=True)

# ================================================================ branch 4
with tabs[4]:
    st.header("Surge pricing does not explain the gap")
    st.write(md(
        f"Surge applies to almost the same share of airport and other trips. With surge held fixed in a regression, the "
        f"airport gap is still **{usds(b4['diff'])}** per km (p {plab(b4.p)}). Each +1.0× of surge adds "
        f"{usd(b4.surge_coef)} per km for any trip."
    ))
    surge_df = pd.DataFrame({"type": ["Airport", "Non-airport"], "v": [A.surge_share, N.surge_share]})
    st.altair_chart(labeled_bars(surge_df, "type", "v", "type", {"Airport": GRAY, "Non-airport": GRAY}, pct,
                                 "Share of trips with surge", horizontal=True, height=160, axis_fmt=".0%")
                    .properties(title="Share of trips with surge: nearly identical"), use_container_width=True)

# ================================================================ branch 5
with tabs[5]:
    st.header("Drivers are not avoiding airport trips")
    st.write(md(
        f"Drivers cancel **{pct(ca.driver_rate)}** of airport requests vs **{pct(cn.driver_rate)}** of others: slightly "
        f"**fewer** (chi-square = {b5.stat:.2f}, p = {b5.p:.2f}), out of {int(ca.requests + cn.requests):,} completed and "
        f"cancelled requests. Rider cancellations look the same for both."
    ))
    canc = pd.DataFrame({
        "row": ["Driver · Airport", "Driver · Non-airport", "Rider · Airport", "Rider · Non-airport"],
        "v": [ca.driver_rate, cn.driver_rate, ca.rider_rate, cn.rider_rate],
    })
    st.altair_chart(labeled_bars(canc, "row", "v", "row",
                                 {"Driver · Airport": BLUE, "Driver · Non-airport": DARK_GRAY,
                                  "Rider · Airport": LIGHT_GRAY, "Rider · Non-airport": LIGHT_GRAY},
                                 pct, "Share of requests cancelled", horizontal=True, height=220, sort=list(canc.row), axis_fmt=".0%")
                    .properties(title="Who cancelled the request"), use_container_width=True)

# ================================================================ prediction
with tabs[6]:
    st.header("Distance and surge predict fare per km; the airport flag adds nothing")
    st.write(md(
        f"Predictors are all known at booking: airport (yes/no), distance, surge and city. Trained on 80% of trips and "
        f"tested on the other 20%. Adding distance, surge and city cuts the error on unseen trips from "
        f"**{usd(model.loc['Airport only'].holdout_rmse)}** to **{usd(full_model.holdout_rmse)}** per km, and the airport "
        f"effect drops to **{usds(full_model.airport_coef)}** (p = {full_model.airport_p:.2f})."
    ))
    st.dataframe(pd.DataFrame({
        "R²": model.r2.map("{:.2f}".format), "Error on unseen trips ($/km)": model.holdout_rmse.map(usd),
        "Airport effect ($/km)": model.airport_coef.map(usds), "p": model.airport_p.map(plab),
    }).rename_axis("Model"), use_container_width=True)

    st.markdown("##### Try it: predict fare per km for a trip")
    if completed is None:
        st.warning("The prediction tool needs rideshare.db in the repository.")
    else:
        m = fit_model(completed)
        c1, c2, c3 = st.columns(3)
        p_city = c1.selectbox("City", CITIES, index=3)
        p_km = c2.slider("Distance (km)", 15, 40, 25, key="p_km")
        p_surge = c3.select_slider("Surge multiplier", options=[1.0, 1.25, 1.5, 1.75, 2.0], value=1.0, key="p_surge")
        x = pd.DataFrame({"airport": [1, 0], "distance_km": [p_km] * 2, "surge_multiplier": [p_surge] * 2, "city": [p_city] * 2})
        pa, po = m.predict(x)
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted, airport trip", f"{usd(pa)}/km")
        r2.metric("Predicted, non-airport trip", f"{usd(po)}/km")
        r3.metric("Difference", f"{usds(pa - po)}/km")
        st.caption("Change the distance or surge and the prediction moves; switching airport on or off changes it by about a cent.")

# ================================================================ explore
with tabs[7]:
    st.header("Explore: pick trips and compare airport vs non-airport yourself")
    if completed is None:
        st.warning("The explorer needs rideshare.db in the repository.")
    else:
        c1, c2, c3, c4 = st.columns([2, 2, 1.3, 1.3])
        sel_cities = c1.multiselect("Cities", CITIES, default=CITIES)
        lo, hi = c2.slider("Distance (km)", 0, 61, (0, 61), help="Try 15–40 km: the distances where both kinds of trip exist.")
        sel_surge = c3.radio("Surge", ["All trips", "No surge", "Surge only"])
        measure = c4.radio("Measure", ["Fare per km", "Fare per minute"])
        col = "fare_per_km" if measure == "Fare per km" else "fare_per_min"
        unit = "km" if col == "fare_per_km" else "minute"

        f = completed[completed.city.isin(sel_cities) & completed.distance_km.between(lo, hi)]
        if sel_surge == "No surge":
            f = f[f.surge_multiplier <= 1]
        elif sel_surge == "Surge only":
            f = f[f.surge_multiplier > 1]
        a, o = f[f.airport == 1][col], f[f.airport == 0][col]
        st.caption(f"{len(f):,} of {len(completed):,} completed trips selected ({len(completed) - len(f):,} filtered out): "
                   f"{len(a):,} airport, {len(o):,} non-airport.")

        if len(a) < 30 or len(o) < 30:
            st.warning("Fewer than 30 trips in one group: widen the selection to compare. (There are no airport trips under 15 km.)")
        else:
            diff, ci_lo, ci_hi, p = welch(a, o)
            clear = p < 0.05
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Airport, per {unit}", usd(a.mean()))
            m2.metric(f"Non-airport, per {unit}", usd(o.mean()))
            with m3:
                st.metric("Difference (airport − other)", usds(diff))
                st.caption(md(f"95% CI {usds(ci_lo)} to {usds(ci_hi)} · p {plab(p)}"))
            size = "a few cents" if abs(diff) < 0.10 else f"{usd(abs(diff))}"
            verdict = (f"a **clear difference** of {size} per {unit}" if clear
                       else f"**no clear difference** (the gap of {size} could be chance)")
            st.write(md(f"In this selection, airport trips earn {usd(a.mean())} per {unit} and other trips {usd(o.mean())}: {verdict}."))
            cmp = pd.DataFrame({"type": ["Airport", "Non-airport"], "v": [a.mean(), o.mean()]})
            st.altair_chart(labeled_bars(cmp, "type", "v", "type", {"Airport": BLUE, "Non-airport": GRAY}, usd,
                                         f"Average fare per {unit}", height=280), use_container_width=True)

# ================================================================ recommendations
with tabs[8]:
    st.header("Fix pay for long trips, not for airports")
    st.write("The decision was whether to raise airport fares or pay drivers an airport bonus. The data supports neither. "
             "The real issue is how long trips pay for a driver’s time.")
    r = st.columns(4)
    r[0].error(md(f"**1. Don’t add an airport surcharge**\n\nThere’s no airport rule in pricing, and at the same distance "
                  f"airport trips already earn {usds(b1_band['diff'])} per km. A surcharge would raise riders’ prices to fix "
                  f"a gap that isn’t about airports."))
    r[1].error(md(f"**2. Don’t pay a blanket airport bonus**\n\nDrivers cancel airport requests less often "
                  f"({pct(ca.driver_rate)} vs {pct(cn.driver_rate)}), so there’s no avoidance for a bonus to fix."))
    r[2].success(md(f"**3. Pay long trips better for time**\n\nAirport trips earn {usds(b3['diff'])} per minute less, and "
                    f"per-km pay keeps falling past 25 km. Test a small long-trip fee or higher per-minute rate for all "
                    f"trips over 30 km."))
    r[3].success(md(f"**4. Pilot it, then measure**\n\nRun it for 8 weeks in New York (largest raw gap, {usds(ny.raw_diff)}/km) "
                    f"against a similar city. Track driver earnings per hour on 25+ km trips, driver cancellations on long "
                    f"trips, and rider bookings and cancellations. Roll out only if it works."))
    st.caption("Stewardship lens: paying drivers fairly for their time honors the principle that “the worker deserves his "
               "wages” (Luke 10:7), and one consistent, transparent price formula for every rider reflects honest dealing "
               "(Proverbs 11:1).")

# ================================================================ method
with tabs[9]:
    st.header("Where the numbers come from")
    st.dataframe(pd.DataFrame([
        ("All trips in the RideShare database", "20,000", "—"),
        ("Joined to pickup and drop-off locations", "20,000", "0"),
        ("Completed trips only (main analysis)", "16,827", "3,173 (2,966 cancelled, 207 in progress)"),
        ("Airport trips: pickup or drop-off in one of 7 airport zones", "5,808", "—"),
        ("Non-airport trips", "11,019", "—"),
        ("Completed + cancelled requests (Branch 5)", "19,793", "207 in progress"),
        ("Trips of 15–40 km (same-distance comparison)", "9,107", "7,720 outside 15–40 km"),
    ], columns=["Step", "Trips", "Dropped"]), hide_index=True, use_container_width=True)
    st.write(md("Baseline check matches the course: 16,827 completed trips, mean fare $35.93, standard deviation $26.44. "
                "Fare per km = total fare ÷ distance; fare per minute = total fare ÷ trip minutes."))
    st.subheader("Assumptions and limits")
    st.markdown(md("""
- **Association, not cause.** These are past trips; the pilot in recommendation 4 is how to test cause.
- **One database, one period.** Every trip from Jan 2022 – Jun 2024 in four cities, not a random sample.
- **Significant isn’t always important.** With thousands of trips, a gap of a few cents per km can be statistically significant without mattering to the business.
- **Straight-line models.** Fare per km falls in a curve with distance; the 15–40 km comparison avoids relying on a straight line.
- **Missing driver costs.** No record of the empty drive back from the airport or of the driver’s share of the fare.
"""))
    st.subheader("All tests")
    t = tests.reset_index()
    fmt = lambda v, u: "—" if pd.isna(v) else (f"{v:+.1%}" if u == "share of requests" else usds(v))
    st.dataframe(pd.DataFrame({
        "Branch": t.branch, "Question": t.question, "Test": t.test,
        "Difference": [fmt(v, u) for v, u in zip(t["diff"], t.unit)],
        "95% CI": [f"{fmt(lo_, u)} to {fmt(hi_, u)}" for lo_, hi_, u in zip(t.ci_lo, t.ci_hi, t.unit)],
        "p": t.p.map(plab),
    }), hide_index=True, use_container_width=True)
    st.caption("SQL: queries/ · Analysis: analysis/analysis.py · Results: data/ · AI use: AI_DISCLOSURE.md")
