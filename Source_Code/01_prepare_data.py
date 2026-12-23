"""Phase 1: inspect the raw file, apply deterministic cleaning, save clean data and reports."""
import hashlib
from sklearn.tree import DecisionTreeClassifier, export_text
from common import *

raw = pd.read_csv(RAW)
d = raw.copy()
d.insert(0, "row_id", np.arange(len(d)))          # permanent id = original file position
d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")

limits = {"relative_humidity_pct": (0, 100), "soil_moisture_pct": (0, 100), "soil_ph": (0, 14),
          "soil_ec_ds_m": (0, 50), "nitrogen_mg_kg": (0, 2000), "phosphorus_mg_kg": (0, 2000),
          "potassium_mg_kg": (0, 2000), "air_temperature_c": (-50, 60), "soil_temperature_c": (-30, 70),
          "atmospheric_pressure_hpa": (850, 1100), "solar_radiation_w_m2": (0, 1400),
          "light_intensity_lux": (0, 150000), "wind_speed_m_s": (0, 75), "wind_direction_deg": (0, 360),
          "rainfall_mm": (0, 300), "leaf_wetness_pct": (0, 100), "co2_ppm": (200, 5000),
          "evapotranspiration_mm": (0, 30), "irrigation_amount_l": (0, 1e6), "water_flow_rate_l_min": (0, 1e4),
          "battery_level_pct": (0, 100), "signal_strength_dbm": (-130, 0), "latitude": (-90, 90),
          "longitude": (-180, 180)}
quality = []
for c in raw.columns:
    lo, hi = limits.get(c, (None, None))
    bad = int(((d[c] < lo) | (d[c] > hi)).sum()) if lo is not None else 0
    quality.append(dict(column=c, dtype=str(d[c].dtype), n_missing=int(d[c].isna().sum()),
                        n_unique=int(d[c].nunique()), n_invalid=bad,
                        valid_range=f"[{lo}, {hi}]" if lo is not None else ""))
quality += [dict(column="__duplicated_rows__", n_invalid=int(raw.duplicated().sum())),
            dict(column="__duplicated_timestamps__", n_invalid=int(d.timestamp.duplicated().sum())),
            dict(column="__unparsed_timestamps__", n_invalid=int(d.timestamp.isna().sum()))]
pd.DataFrame(quality).to_csv(TAB / "data_quality_report.csv", index=False)
assert sum(q["n_invalid"] for q in quality) == 0 and d[raw.columns].isna().sum().sum() == 0

# Leakage evidence (development period only)
dev = d.sort_values("timestamp").iloc[: int(len(d) * (1 - TEST_FRAC)) - GAP]
ct = pd.crosstab(dev.irrigation_status, dev[TARGET])
ct.to_csv(TAB / "leakage_irrigation_crosstab.csv")
tree = DecisionTreeClassifier(max_depth=6, random_state=SEED).fit(dev[RULE_VARS], dev[TARGET])
rule_acc = tree.score(dev[RULE_VARS], dev[TARGET])
(TAB / "label_rule_tree.txt").write_text(
    f"Training accuracy of a depth-6 tree on 3 variables: {rule_acc:.4f}\n\n"
    + export_text(tree, feature_names=RULE_VARS))

decisions = [
    ("all rows", "keep", "No missing, invalid or duplicated values", "data_quality_report.csv", "fixed"),
    ("timestamp", "parse as datetime", "Required for ordering", "30-minute regular grid", "fixed")]
decisions += [(c, "remove (target leakage)", "Irrigation is a response to the dry-stress condition",
               "irrigation On iff label is Dry_Stress", "fixed") for c in LEAKAGE]
decisions += [(c, "move to metadata", "Audit/grouping information, not a sensor predictor",
               "Sensor IDs and coordinates are not stable locations", "fixed") for c in META]
decisions += [(c, "keep, flagged", "Available at prediction time, but the label looks rule-derived from it",
               f"3-variable tree accuracy {rule_acc:.4f}; sensitivity run S1 removes it", "fixed") for c in RULE_VARS]
decisions.append(("extreme values", "keep", "Physically plausible episodes", "range checks; clipping tested as C4", "fixed"))
pd.DataFrame(decisions, columns=["column_or_rule", "action", "reason", "evidence", "fixed_or_learned"]
             ).to_csv(DATA / "cleaning_decisions.csv", index=False)

clean = d.drop(columns=LEAKAGE + META)
clean.to_csv(DATA / "data_clean.csv", index=False)
d[["row_id"] + META].to_csv(DATA / "data_metadata.csv", index=False)
dist = d[TARGET].value_counts().rename_axis("class").reset_index(name="count")
dist["percentage"] = (100 * dist["count"] / len(d)).round(2)
dist.to_csv(TAB / "class_distribution.csv", index=False)
save_json({"source_file": RAW.name, "source_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
           "source_url": "https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset",
           "version": VERSION, "row_count": len(clean), "columns": list(clean.columns), "target": TARGET,
           "row_id": "0-based position in the original CSV", "timestamp_frequency": "30min",
           "removed_leakage": LEAKAGE, "script": "01_prepare_data.py"}, "dataset_manifest.json")
print(dist, "\nrule tree accuracy", rule_acc)
