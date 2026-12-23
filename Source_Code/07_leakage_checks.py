"""Mandatory leakage checks on the saved partitions and folds."""
import json
from common import *
d = load_clean().set_index("row_id")
ids = {p: set(pd.read_csv(DATA / f"{p}_index.csv").row_id) for p in ["dev", "gap", "test"]}
res = [("row_id unique", d.index.is_unique),
       ("dev, gap, test disjoint", not (ids["dev"] & ids["test"] or ids["dev"] & ids["gap"] or ids["gap"] & ids["test"])),
       ("leakage columns absent", not set(LEAKAGE) & set(d.columns))]
for stem in ["stratified", "stratified5", "temporal", "spatial", "spatial_zone"]:
    folds = json.loads((DATA / f"splits_{stem}.json").read_text())
    res.append((f"{stem}: train/validation disjoint", all(not set(f["train_row_ids"]) & set(f["validation_row_ids"]) for f in folds)))
    res.append((f"{stem}: no test row in folds", all(not ids["test"] & set(f["train_row_ids"] + f["validation_row_ids"]) for f in folds)))
    if stem == "temporal":
        res.append(("temporal order and 48-row gap", all(len(f["gap_row_ids"]) == GAP and
            d.loc[f["train_row_ids"], "timestamp"].max() < d.loc[f["validation_row_ids"], "timestamp"].min() for f in folds)))
    if stem.startswith("spatial"):
        res.append((f"{stem}: group isolation", all(not set(f["train_group_ids"]) & set(f["validation_group_ids"]) for f in folds)))
out = pd.DataFrame(res, columns=["check", "passed"]); out.to_csv(TAB / "leakage_checks.csv", index=False)
print(out.to_string()); assert out.passed.all()
