"""Step 10: causal, per-sensor temporal features (past observations only)."""
from common import *

SOURCES = ["air_temperature_c", "relative_humidity_pct", "soil_temperature_c", "soil_moisture_pct"]

def build_features(d):
    d = d.sort_values(["sensor_node_id", "timestamp"]).copy()
    hour = d.timestamp.dt.hour + d.timestamp.dt.minute / 60
    out = pd.DataFrame({"row_id": d.row_id, "hour_sin": np.sin(2 * np.pi * hour / 24),
                        "hour_cos": np.cos(2 * np.pi * hour / 24)})
    g = d.groupby("sensor_node_id")
    out["hours_since_prev"] = g.timestamp.diff().dt.total_seconds() / 3600
    for c in SOURCES:
        out[f"{c}_lag1"], out[f"{c}_lag2"] = g[c].shift(1), g[c].shift(2)
        out[f"{c}_past6_mean"] = g[c].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    return out.sort_values("row_id").reset_index(drop=True)

if __name__ == "__main__":
    build_features(load_clean()).to_csv(DATA / "temporal_features.csv", index=False)
    save_json({"source_columns": SOURCES, "grouping": "sensor_node_id", "direction": "past only (shift >= 1)",
        "formulas": {"hour_sin": "sin(2*pi*hour/24)", "hour_cos": "cos(2*pi*hour/24)",
                     "lag_k": "value k readings earlier, same sensor", "past6_mean": "mean of up to 6 previous readings",
                     "hours_since_prev": "time since previous reading of the sensor"},
        "boundary_handling": "first readings stay NaN; median imputer fitted on the training fold",
        "availability": "past feature measurements are assumed available at prediction time; the target is never lagged"},
        "temporal_feature_manifest.json")
