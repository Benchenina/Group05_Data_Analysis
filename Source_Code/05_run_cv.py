"""Step 11: evaluate every experiment on the saved folds (development set only). Resumable."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, precision_recall_fscore_support
from modeling import *

CACHE = ROOT / "cv_cache"; CACHE.mkdir(exist_ok=True)
d = load_clean().set_index("row_id", drop=False)
feats = pd.read_csv(DATA / "temporal_features.csv").set_index("row_id")
BASE_COLS = [c for c in d.columns if c not in ["row_id", "timestamp", TARGET] + META]
ENG = list(feats.columns)
d = d.join(feats)
y = d[TARGET].map({c: i for i, c in enumerate(CLASSES)})
SCHEMES = {s: json.loads((DATA / f"splits_{f}.json").read_text()) for s, f in
           [("stratified", "stratified5"), ("temporal", "temporal"), ("group_sensor", "spatial"), ("group_zone", "spatial_zone")]}

def run(scheme, folds, model, config, opt):
    key = CACHE / f"{scheme}__{model}__{config}.pkl"
    if key.exists(): return
    cols = [c for c in BASE_COLS if not (opt.get("drop_rule") and c in RULE_VARS)] + (ENG if opt.get("features") else [])
    metrics, preds = [], []
    for fold in folds:
        tr, va = fold["train_row_ids"], fold["validation_row_ids"]
        pipe = make_pipeline(model, cols, opt.get("scaler"), opt.get("clip", False))
        t = time.time(); pipe.fit(d.loc[tr, cols], y.loc[tr]); fit = time.time() - t
        t = time.time(); proba = pipe.predict_proba(d.loc[va, cols]); inf = time.time() - t
        cls = pipe.named_steps["model"].classes_
        full = np.zeros((len(va), 5)); full[:, cls] = proba
        yt, yp = y.loc[va].values, cls[proba.argmax(1)]
        P, R, F, _ = precision_recall_fscore_support(yt, yp, labels=range(5), zero_division=0)
        row = dict(validation_strategy=scheme, repeat_id=fold.get("repeat_id", 0), fold_id=fold["fold_id"],
                   model_name=model, preprocessing_config=config, accuracy=accuracy_score(yt, yp),
                   macro_f1=f1_score(yt, yp, average="macro"), weighted_f1=f1_score(yt, yp, average="weighted"),
                   balanced_accuracy=balanced_accuracy_score(yt, yp), train_time_sec=fit, inference_time_sec=inf,
                   n_train=len(tr), n_validation=len(va), n_features=len(cols))
        for i, c in enumerate(CLASSES):
            row.update({f"precision_{c}": P[i], f"recall_{c}": R[i], f"f1_{c}": F[i]})
        metrics.append(row)
        p = pd.DataFrame(full.round(4), columns=[f"proba_{c}" for c in CLASSES])
        p.insert(0, "row_id", va); p.insert(1, "y_true", np.array(CLASSES)[yt]); p.insert(2, "y_pred", np.array(CLASSES)[yp])
        p["validation_strategy"], p["repeat_id"], p["fold_id"] = scheme, row["repeat_id"], fold["fold_id"]
        p["model_name"], p["preprocessing_config"] = model, config
        preds.append(p)
    pd.to_pickle((pd.DataFrame(metrics), pd.concat(preds)), key)
    m = pd.DataFrame(metrics)
    print(f"{scheme:13s} {model:17s} {config:16s} F1={m.macro_f1.mean():.3f} fit={m.train_time_sec.mean():.1f}s", flush=True)

if __name__ == "__main__":
    budget, start = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9, time.time()
    slow = {"svm": 3, "stacking": 2, "mlp": 1}
    todo = [(s, m, c, o) for m, c, o in sorted(experiments(), key=lambda e: slow.get(e[0], 0)) for s in SCHEMES
            if not (CACHE / f"{s}__{m}__{c}.pkl").exists()]
    for s, m, c, o in todo:
        if time.time() - start > budget: break
        run(s, SCHEMES[s], m, c, o)
    left = sum(not (CACHE / f"{s}__{m}__{c}.pkl").exists() for m, c, _ in experiments() for s in SCHEMES)
    print("remaining", left)
