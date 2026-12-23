"""Phase 2: time axis, spatial diagnostics, temporal dependence, drift and lead-lag."""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from common import *

d = load_clean().sort_values("timestamp").reset_index(drop=True)
def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()

dt = d.timestamp.diff().dt.total_seconds().div(60).dropna()
span = pd.date_range(d.timestamp.min(), d.timestamp.max(), freq="30min")
pd.DataFrame([dict(n_timestamps=len(d), t_min=d.timestamp.min(), t_max=d.timestamp.max(),
    duplicates=int(d.timestamp.duplicated().sum()), median_interval_min=dt.median(), min_interval_min=dt.min(),
    max_interval_min=dt.max(), missing_intervals=len(span) - d.timestamp.nunique(), regular=bool((dt == 30).all()))]
    ).to_csv(TAB / "timestamp_summary.csv", index=False)
plt.figure(figsize=(12, 3)); plt.plot(d.timestamp.iloc[1:], dt, lw=.8)
plt.ylabel("interval (min)"); plt.title("Interval between consecutive observations"); save("timestamp_checks.png")

# Spatial diagnostics
rows = []
for col in ["sensor_node_id", "field_zone"]:
    for g, x in d.groupby(col):
        rows.append(dict(candidate_group=col, group=g, n_observations=len(x), n_zones=x.field_zone.nunique(),
            n_sensors=x.sensor_node_id.nunique(), lat_min=x.latitude.min(), lat_max=x.latitude.max(),
            lon_min=x.longitude.min(), lon_max=x.longitude.max(), lat_std=x.latitude.std(),
            lon_std=x.longitude.std(), coordinates_stable=bool(x.latitude.nunique() == 1)))
pd.DataFrame(rows).to_csv(TAB / "spatial_diagnostics.csv", index=False)
ct = pd.crosstab(d.sensor_node_id, d.field_zone); ct.to_csv(TAB / "sensor_zone_cross_tab.csv")
plt.figure(figsize=(8, 6))
for s in sorted(d.sensor_node_id.unique())[:4]:
    x = d[d.sensor_node_id == s]; plt.scatter(x.longitude, x.latitude, s=5, label=s)
plt.legend(); plt.title("Coordinates of four sensors (no stable position)"); save("sensor_coordinates.png")
(DATA / "spatial_group_decision.md").write_text(f"""# Spatial grouping decision (Group 05)

**Evidence**
- {d.sensor_node_id.nunique()} sensor IDs; each appears in {ct.gt(0).sum(1).min()} to {ct.gt(0).sum(1).max()} of the 5 zones.
- Latitude/longitude vary within every sensor over almost the whole study area.
- Zones contain all sensors and their coordinate boxes overlap.

**Decision.** A reliable *spatial* GroupKFold is **not** possible: neither `sensor_node_id` nor `field_zone`
identifies a stable physical unit. GroupKFold by each is still run because workflow Step 11.1 asks for it,
but it is reported only as an **unseen-ID / unseen-label diagnostic**, never as unseen-location generalisation.
""", encoding="utf-8")

# Per node temporal table (standard schema)
num = [c for c in d.select_dtypes("number").columns if c not in ("row_id", "latitude", "longitude")]
rows = []
for node, x in d.groupby("sensor_node_id"):
    gaps = x.timestamp.diff().dt.total_seconds().dropna()
    days = (x.timestamp - x.timestamp.min()).dt.total_seconds() / 86400
    drift_p = stats.chi2_contingency(pd.crosstab(x.timestamp.dt.month, x[TARGET]))[1]
    for c in num:
        s = x[c]; a = acf(s, nlags=24, fft=True); tr = stats.linregress(days, s)
        rows.append(dict(variable=c, node_id=node, n_records=len(x), t_min=x.timestamp.min(), t_max=x.timestamp.max(),
            sampling_interval_median_sec=gaps.median(), sampling_interval_std_sec=gaps.std(),
            # nodes have no declared schedule, so missingness is relative to the node median interval
            pct_missing_intervals=100 * max(0, 1 - len(gaps) / (gaps.sum() / gaps.median())),
            acf_lag1=a[1], acf_lag24=a[24], ljung_box_p=acorr_ljungbox(s, lags=[24]).lb_pvalue.iloc[0],
            adf_p=adfuller(s, maxlag=12, autolag=None)[1], trend_slope_per_day=tr.slope, trend_pval=tr.pvalue,
            diurnal_amplitude=np.ptp(x.groupby(x.timestamp.dt.hour)[c].mean()),
            seasonal_amplitude=np.ptp(x.groupby(x.timestamp.dt.month)[c].mean()), class_drift_pval=drift_p,
            notes="irregular per-node series; lags are in samples, not hours"))
pd.DataFrame(rows).to_csv(TAB / "Exploratory_temporal.csv", index=False)

# Global 30-minute series
key = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "solar_radiation_w_m2"]
rows = []
for c in num:
    s = d[c]; a = acf(s, nlags=48, fft=True)
    ap, kp = adfuller(s, maxlag=48, autolag=None)[1], kpss(s, regression="c", nlags="auto")[1]
    lb = acorr_ljungbox(s, lags=[48]).lb_pvalue.iloc[0]
    rows.append(dict(variable=c, acf_lag1=a[1], acf_lag48=a[48], ljung_box_p=lb, adf_p=ap, kpss_p=kp,
        interpretation=("dependent" if lb < .05 else "no detectable autocorrelation") + "; " +
        ("stationary by ADF/KPSS" if ap < .05 and kp > .05 else "stationarity mixed or rejected")))
pd.DataFrame(rows).to_csv(TAB / "stationarity_tests.csv", index=False)
fig, ax = plt.subplots(4, 2, figsize=(12, 11))
for i, c in enumerate(key):
    plot_acf(d[c], lags=96, ax=ax[i, 0], title=f"ACF {c}"); plot_pacf(d[c], lags=96, ax=ax[i, 1], title=f"PACF {c}")
save("acf_pacf.png")
fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
for a, c in zip(ax, key): a.plot(d.timestamp, d[c].rolling(48).mean()); a.set_title(c + " (daily rolling mean)")
save("variables_over_time.png")
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for a, c in zip(ax.flat, key):
    d.groupby(d.timestamp.dt.hour)[c].mean().plot(ax=a, marker="o", title=c); a.set_xlabel("hour")
save("seasonality_mesure.png")
m = pd.crosstab(d.timestamp.dt.month, d[TARGET], normalize="index")
m.to_csv(TAB / "target_drift_by_month.csv")
m.plot.bar(stacked=True, figsize=(11, 5)); plt.title("Class share by month"); plt.ylabel("share"); save("target_drift_mesure.png")
d.groupby(d.timestamp.dt.hour).size().plot.bar(figsize=(11, 3.5), title="Observations per hour of day"); save("date_per_hour.png")
p = stats.chi2_contingency(pd.crosstab(d.timestamp.dt.month, d[TARGET]))[1]
pd.DataFrame([{"test": "chi2 class vs month", "p_value": p}]).to_csv(TAB / "target_drift_test.csv", index=False)

# Lead-lag within +/- 6 h (12 steps). lag > 0 means x is in the PAST of y.
pairs = [("air_temperature_c", "soil_temperature_c"), ("solar_radiation_w_m2", "air_temperature_c"),
         ("relative_humidity_pct", "leaf_wetness_pct"), ("rainfall_mm", "soil_moisture_pct"),
         ("air_temperature_c", "relative_humidity_pct")]
fig, ax = plt.subplots(len(pairs), 1, figsize=(10, 12)); rows = []
for a, (x, y) in zip(ax, pairs):
    vals = {k: d[x].shift(k).corr(d[y]) for k in range(-12, 13)}
    best = max(vals, key=lambda k: abs(vals[k]))
    for k, v in vals.items():
        rows.append(dict(x=x, y=y, lag_steps=k, lag_hours=k / 2, correlation=v, selected=k == best,
            direction="FUTURE-directed (not usable)" if k < 0 else "present" if k == 0 else "past-to-present"))
    a.bar([k / 2 for k in vals], list(vals.values()), width=.35); a.set_title(f"{x}(t-lag) vs {y}(t)"); a.set_xlabel("lag (h)")
save("lead_lag_plot.png")
pd.DataFrame(rows).to_csv(TAB / "lead_lag_analysis.csv", index=False)
print(pd.read_csv(TAB / "stationarity_tests.csv").head(8).to_string()); print(m.round(3)); print("drift p", p)
print(pd.DataFrame(rows).query("selected").to_string())
