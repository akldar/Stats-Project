"""RideShare airport analysis: builds every dataset on the dashboard from rideshare.db."""
import sys, json, sqlite3
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

DB = sys.argv[1] if len(sys.argv) > 1 else "rideshare.db"   # run from the repo root
OUT = sys.argv[2] if len(sys.argv) > 2 else "data"
con = sqlite3.connect(DB)
alltrips = pd.read_sql("""
    SELECT t.*, p.zone_type AS pickup_zone, d.zone_type AS dropoff_zone, p.city
    FROM trips t
    JOIN locations p ON p.location_id = t.pickup_location_id
    JOIN locations d ON d.location_id = t.dropoff_location_id""", con)
alltrips["airport"] = ((alltrips.pickup_zone == "airport") | (alltrips.dropoff_zone == "airport")).astype(int)
t = alltrips[alltrips.status == "completed"].copy()          # completed trips only
t["fare_per_km"] = t.total_fare / t.distance_km
t["fare_per_min"] = t.total_fare / t.duration_mins
A, N = t[t.airport == 1], t[t.airport == 0]
print(f"All trips: {len(alltrips):,}; completed: {len(t):,} ({len(alltrips) - len(t):,} dropped); "
      f"airport: {len(A):,}; non-airport: {len(N):,}")
print(f"Baseline: mean fare ${t.total_fare.mean():.2f}, SD ${t.total_fare.std():.2f} (expected $35.93, $26.44)")
band = t[(t.distance_km >= 15) & (t.distance_km <= 40)]      # distances where both kinds of trip exist

def r(x, k=4):
    return None if x is None or pd.isna(x) else round(float(x), k) + 0.0

def plab(p):
    return None if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")

def welch(x, y):
    res = stats.ttest_ind(x, y, equal_var=False)
    d = x.mean() - y.mean(); se = np.sqrt(x.var() / len(x) + y.var() / len(y))
    return dict(airport=r(x.mean()), other=r(y.mean()), diff=r(d), ci_lo=r(d - 1.96 * se),
                ci_hi=r(d + 1.96 * se), stat=r(res.statistic, 2), p=r(res.pvalue, 6),
                n_airport=len(x), n_other=len(y))

def save(name, rows, note):
    """Write one result file to data/ (read by app.py). `note` documents what the rows mean."""
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

# 1. Group profile
groups = []
for label, g in [("Airport", A), ("Non-airport", N)]:
    groups.append(dict(group=label, trips=len(g), avg_fare=r(g.total_fare.mean(), 2),
                       avg_km=r(g.distance_km.mean(), 2), avg_min=r(g.duration_mins.mean(), 2),
                       fare_per_km=r(g.fare_per_km.mean()), median_fare_per_km=r(g.fare_per_km.median()),
                       fare_per_min=r(g.fare_per_min.mean()), surge_share=r((g.surge_multiplier > 1).mean())))
save("groups", groups, "Completed trips. Airport = pickup or drop-off in an airport zone.")

# 2. Pricing formula behind every fare
pm = smf.ols("base_fare ~ distance_km + duration_mins + airport", t).fit()
pricing = [dict(term=k, label=l, coef=r(pm.params[k], 3), p=r(pm.pvalues[k], 6)) for k, l in
           [("Intercept", "Flat fee per trip ($)"), ("distance_km", "Per km ($)"),
            ("duration_mins", "Per minute ($)"), ("airport", "Airport adjustment ($)")]]
for row in pricing: row["p_label"] = plab(row["p"])
pricing.append(dict(term="r2", label="R² (share of base fare explained)", coef=r(pm.rsquared, 4), p=None))
save("pricing", pricing, "Regression of base_fare on distance, minutes and airport. total_fare = base_fare × surge_multiplier.")

# 3. Fare per km by distance band
bins = [0, 5, 10, 15, 20, 25, 30, 40, 61]
labels = ["0–5", "5–10", "10–15", "15–20", "20–25", "25–30", "30–40", "40+"]
t["band"] = pd.cut(t.distance_km, bins, labels=labels)
by_d = []
for lab in labels:
    g = t[t.band == lab]; a, n = g[g.airport == 1], g[g.airport == 0]
    by_d.append(dict(band=lab, airport_fpk=r(a.fare_per_km.mean()) if len(a) >= 30 else None,
                     other_fpk=r(n.fare_per_km.mean()) if len(n) >= 30 else None,
                     airport_n=len(a), other_n=len(n)))
save("by_distance", by_d, "Mean fare per km in each distance band (km). Bands with fewer than 30 trips are left blank.")

# 4. Tests, one row per branch
tests = []
def add(id_, branch, question, test, unit, d, extra=None):
    row = dict(id=id_, branch=branch, question=question, test=test, unit=unit, **d)
    row.update(extra or {}); tests.append(row)
add("central", "Central", "Do airport trips earn more per km?", "Two-sample t-test", "$/km", welch(A.fare_per_km, N.fare_per_km))
m1 = smf.ols("fare_per_km ~ distance_km + airport", t).fit(); ci = m1.conf_int().loc["airport"]
add("b1_reg", "1. Trip length", "Is the gap still there once distance is held fixed?", "Linear regression (airport coefficient)", "$/km",
    dict(airport=None, other=None, diff=r(m1.params["airport"]), ci_lo=r(ci[0]), ci_hi=r(ci[1]), stat=r(m1.tvalues["airport"], 2),
         p=r(m1.pvalues["airport"], 6), n_airport=len(A), n_other=len(N)), dict(r2=r(m1.rsquared)))
add("b1_band", "1. Trip length", "Same comparison, only trips of 15–40 km", "Two-sample t-test", "$/km",
    welch(band[band.airport == 1].fare_per_km, band[band.airport == 0].fare_per_km))
add("b3", "3. Driver time", "Do airport trips earn less per minute?", "Two-sample t-test", "$/min", welch(A.fare_per_min, N.fare_per_min))
m4 = smf.ols("fare_per_km ~ airport + surge_multiplier", t).fit(); ci = m4.conf_int().loc["airport"]
add("b4", "4. Surge", "Does surge pricing explain the gap?", "Linear regression (airport coefficient, surge held fixed)", "$/km",
    dict(airport=r((A.surge_multiplier > 1).mean()), other=r((N.surge_multiplier > 1).mean()), diff=r(m4.params["airport"]),
         ci_lo=r(ci[0]), ci_hi=r(ci[1]), stat=r(m4.tvalues["airport"], 2), p=r(m4.pvalues["airport"], 6),
         n_airport=len(A), n_other=len(N)), dict(surge_coef=r(m4.params["surge_multiplier"]), r2=r(m4.rsquared)))
# 5. Driver cancellations (completed + cancelled requests)
req = alltrips[alltrips.status.isin(["completed", "cancelled"])].merge(
    pd.read_sql("SELECT trip_id, cancelled_by FROM cancellations", con), on="trip_id", how="left")
req["driver_cancel"] = (req.cancelled_by == "driver").astype(int)
req["rider_cancel"] = (req.cancelled_by == "rider").astype(int)
chi = stats.chi2_contingency(pd.crosstab(req.airport, req.driver_cancel))
ra, rn = req[req.airport == 1].driver_cancel, req[req.airport == 0].driver_cancel
d = ra.mean() - rn.mean(); se = np.sqrt(ra.mean() * (1 - ra.mean()) / len(ra) + rn.mean() * (1 - rn.mean()) / len(rn))
add("b5", "5. Driver cancellations", "Do drivers cancel airport trips more often?", "Chi-square test", "share of requests",
    dict(airport=r(ra.mean()), other=r(rn.mean()), diff=r(d), ci_lo=r(d - 1.96 * se), ci_hi=r(d + 1.96 * se),
         stat=r(chi[0], 2), p=r(chi[1], 6), n_airport=len(ra), n_other=len(rn)))
for row in tests: row["p_label"] = plab(row["p"])
save("tests", tests, "Airport minus non-airport. ci_lo/ci_hi = 95% confidence interval for diff. p = p-value.")

cancels = [dict(group=l, requests=len(g), driver_cancels=int(g.driver_cancel.sum()), driver_rate=r(g.driver_cancel.mean()),
                rider_cancels=int(g.rider_cancel.sum()), rider_rate=r(g.rider_cancel.mean()))
           for l, g in [("Airport", req[req.airport == 1]), ("Non-airport", req[req.airport == 0])]]
save("cancels", cancels, "Completed and cancelled requests; in-progress trips excluded.")

# 6. Cities: raw gap and gap at matched distance (15–40 km)
cities = []
for city, g in t.groupby("city"):
    raw = welch(g[g.airport == 1].fare_per_km, g[g.airport == 0].fare_per_km)
    gb = g[(g.distance_km >= 15) & (g.distance_km <= 40)]
    mat = welch(gb[gb.airport == 1].fare_per_km, gb[gb.airport == 0].fare_per_km)
    cities.append(dict(city=city, airport_fpk=raw["airport"], other_fpk=raw["other"], raw_diff=raw["diff"],
                       raw_lo=raw["ci_lo"], raw_hi=raw["ci_hi"], raw_p=raw["p"], matched_diff=mat["diff"],
                       matched_lo=mat["ci_lo"], matched_hi=mat["ci_hi"], matched_p=mat["p"]))
for row in cities: row["raw_p_label"], row["matched_p_label"] = plab(row["raw_p"]), plab(row["matched_p"])
save("by_city", cities, "Airport minus non-airport fare per km, all trips and 15–40 km trips only, with 95% intervals.")

# 7. Predictive model, scored on 20% of trips held out
mask = np.random.default_rng(42).random(len(t)) < 0.8
train, test = t[mask], t[~mask]
models = []
for name, f in [("Airport only", "fare_per_km ~ airport"),
                ("Airport + distance + surge + city", "fare_per_km ~ airport + distance_km + surge_multiplier + C(city)")]:
    m = smf.ols(f, train).fit()
    models.append(dict(model=name, r2=r(m.rsquared), holdout_rmse=r(np.sqrt(((test.fare_per_km - m.predict(test)) ** 2).mean())),
                       airport_coef=r(m.params["airport"]), airport_p=r(m.pvalues["airport"], 6)))
for row in models: row["airport_p_label"] = plab(row["airport_p"])
save("model", models, "Linear regression trained on 80% of completed trips (seed 42); RMSE in $/km on the other 20%.")
print(json.dumps(dict(groups=groups, pricing=pricing, tests=tests, cancels=cancels, cities=cities, models=models, by_d=by_d), indent=1))
