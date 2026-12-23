"""Shared paths, constants and helpers (Group 05: Benchenina Souhaib Meheni, Brahmi Abbes)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, TAB = ROOT / "Data", ROOT / "Results" / "Figures", ROOT / "Results" / "Tables"
RAW = DATA / "precision_agriculture_dataset.csv"
SEED, GAP, TEST_FRAC, GROUP_ID, VERSION = 42, 48, 0.20, "G05", "1.0"
TARGET = "environmental_condition"
CLASSES = ["Adverse", "Dry_Stress", "Heat_Stress", "High_Humidity", "Optimal"]
LEAKAGE = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]
META = ["sensor_node_id", "field_zone", "latitude", "longitude"]
CATEG = ["crop_type", "growth_stage", "sensor_status"]
RULE_VARS = ["soil_moisture_pct", "relative_humidity_pct", "air_temperature_c"]


def save_json(obj, name):
    (DATA / name).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def load_clean():
    d = pd.read_csv(DATA / "data_clean.csv", parse_dates=["timestamp"])
    return d.merge(pd.read_csv(DATA / "data_metadata.csv"), on="row_id", validate="1:1")


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns; thresholds are learned from the training fold only."""
    def __init__(self, low=0.01, high=0.99):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanquantile(X, self.low, axis=0), np.nanquantile(X, self.high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
