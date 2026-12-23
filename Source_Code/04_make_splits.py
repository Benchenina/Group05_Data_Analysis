"""Phase 3: development/gap/test partitions and all cross-validation folds."""
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, GroupKFold
from common import *

d = load_clean().sort_values("timestamp").reset_index(drop=True)
n_test = int(len(d) * TEST_FRAC)
parts = {"development": d.iloc[:-(n_test + GAP)], "gap": d.iloc[-(n_test + GAP):-n_test], "test": d.iloc[-n_test:]}
for name, file in zip(parts, ["dev_index", "gap_index", "test_index"]):
    parts[name][["row_id", "timestamp"]].assign(partition=name).to_csv(DATA / f"{file}.csv", index=False)
save_json({"rule": "chronological: last 20% is test, preceded by a 48-row (24 h) gap", "dataset_version": VERSION,
    "partitions": {k: {"rows": len(v), "start": v.timestamp.min(), "end": v.timestamp.max()} for k, v in parts.items()}},
    "split_summary.json")
dev = parts["development"].reset_index(drop=True)
y, ids = dev[TARGET].values, dev.row_id.values

def counts(frame, keys):
    c = frame.merge(d[["row_id", TARGET]], on="row_id").groupby(keys + ["split", TARGET]).size().reset_index(name="count")
    c["proportion"] = c["count"] / c.groupby(keys + ["split"])["count"].transform("sum")
    return c.rename(columns={TARGET: "class"})

def stratified(n, repeats, stem):
    rows, js = [], []
    for r in range(repeats):
        for f, (tr, va) in enumerate(StratifiedKFold(n, shuffle=True, random_state=SEED + r).split(ids, y)):
            assert not set(ids[tr]) & set(ids[va])
            rows += [pd.DataFrame({"repeat_id": r, "fold_id": f, "row_id": ids[i], "split": s})
                     for i, s in ((tr, "train"), (va, "validation"))]
            js.append({"repeat_id": r, "fold_id": f, "train_row_ids": ids[tr].tolist(), "validation_row_ids": ids[va].tolist()})
    t = pd.concat(rows); t.to_csv(DATA / f"splits_{stem}.csv", index=False); save_json(js, f"splits_{stem}.json")
    counts(t, ["repeat_id", "fold_id"]).to_csv(DATA / f"{stem}_class_counts.csv", index=False)
    save_json({"n_splits": n, "n_repeats": repeats, "seeds": [SEED + r for r in range(repeats)], "target": TARGET,
               "dataset_version": VERSION}, f"{stem}_cv_config.json")

stratified(10, 3, "stratified")          # Step 6
stratified(5, 1, "stratified5")          # Step 11 comparison

rows, js, summ = [], [], []
for f, (tr, va) in enumerate(TimeSeriesSplit(5, gap=GAP).split(dev)):
    gp = np.arange(tr[-1] + 1, va[0])
    assert dev.timestamp.iloc[tr].max() < dev.timestamp.iloc[va].min() and len(gp) == GAP
    rec = {"fold_id": f}
    for i, s in ((tr, "train"), (gp, "gap"), (va, "validation")):
        rows.append(pd.DataFrame({"fold_id": f, "row_id": ids[i], "timestamp": dev.timestamp.iloc[i].values, "split": s}))
        rec[f"{s}_row_ids"] = ids[i].tolist()
        summ.append(dict(fold_id=f, split=s, rows=len(i), start=dev.timestamp.iloc[i].min(), end=dev.timestamp.iloc[i].max()))
    js.append(rec)
t = pd.concat(rows); t.to_csv(DATA / "splits_temporal.csv", index=False); save_json(js, "splits_temporal.json")
pd.DataFrame(summ).to_csv(DATA / "temporal_fold_summary.csv", index=False)
counts(t, ["fold_id"]).to_csv(DATA / "temporal_class_counts.csv", index=False)
save_json({"n_splits": 5, "gap": GAP, "timestamp_column": "timestamp", "ordering": "ascending", "dataset_version": VERSION},
          "temporal_cv_config.json")

for col, stem in (("sensor_node_id", "spatial"), ("field_zone", "spatial_zone")):
    rows, js = [], []
    for f, (tr, va) in enumerate(GroupKFold(5).split(ids, y, dev[col])):
        gtr, gva = sorted(set(dev[col].iloc[tr])), sorted(set(dev[col].iloc[va]))
        assert not set(gtr) & set(gva)
        rows += [pd.DataFrame({"fold_id": f, "row_id": ids[i], "group_id": dev[col].iloc[i].values, "split": s})
                 for i, s in ((tr, "train"), (va, "validation"))]
        js.append({"fold_id": f, "train_group_ids": gtr, "validation_group_ids": gva,
                   "train_row_ids": ids[tr].tolist(), "validation_row_ids": ids[va].tolist()})
    pd.concat(rows).to_csv(DATA / f"splits_{stem}.csv", index=False); save_json(js, f"splits_{stem}.json")
    save_json({"grouping_column": col, "n_splits": 5, "dataset_version": VERSION,
               "interpretation": "diagnostic only, see spatial_group_decision.md"}, f"{stem}_cv_config.json")
print({k: len(v) for k, v in parts.items()})
print(pd.read_csv(DATA / "temporal_class_counts.csv").pivot_table(index=["fold_id", "split"], columns="class", values="count"))
