"""10x3 confirmation of leading models, then consolidate all folds into the required tables and figures."""
import json, time, platform, importlib, datetime as dt, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from importlib import import_module
from modeling import *
cv = import_module("05_run_cv")

folds30 = json.loads((DATA / "splits_stratified.json").read_text())
opts = {(m, c): o for m, c, o in experiments()}
for m, c in [("decision_tree", "C1_basic"), ("random_forest", "C1_basic"), ("xgboost", "C1_basic"),
             ("lightgbm", "C1_basic"), ("logreg", "C5_features")]:
    cv.run("stratified_10x3", folds30, m, c, opts[(m, c)])

parts = [pd.read_pickle(p) for p in sorted(cv.CACHE.glob("*.pkl"))]
M = pd.concat([a for a, _ in parts], ignore_index=True)
M.to_csv(TAB / "fold_metrics.csv", index=False)
P = pd.concat([b for _, b in parts], ignore_index=True)
P.to_csv(TAB / "fold_predictions.csv", index=False)

keys = ["validation_strategy", "model_name", "preprocessing_config"]
mets = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
per = [c for c in M if c.startswith(("precision_", "recall_", "f1_"))]
A = M.groupby(keys)[mets + ["train_time_sec", "inference_time_sec"]].agg(["mean", "std"])
A.columns = ["_".join(c) for c in A.columns]
A = A.join(M.groupby(keys)[per].mean()).join(M.groupby(keys).size().rename("n_folds")).reset_index()
A.to_csv(TAB / "compare_cv_results.csv", index=False)

# Standard schema
rs = dict(binome_id=GROUP_ID, dataset_split="validation", random_state=SEED)
R = []
for _, r in M.iterrows():
    for k in ["macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"]:
        name = {"macro_f1": "f1_macro", "weighted_f1": "f1_weighted"}.get(k, k)
        R.append(dict(rs, model_id=r.model_name, model_family=FAMILY[r.model_name], cv_scheme=r.validation_strategy,
            cv_repetition=r.repeat_id, cv_fold=r.fold_id, niveau="fold", metric=name, value=r[k], std=np.nan,
            n_samples=r.n_validation, train_size=1.0, fit_time_sec=r.train_time_sec,
            inference_time_sec=r.inference_time_sec, n_features=r.n_features, notes=r.preprocessing_config))
R = pd.DataFrame(R)
g = R.groupby(["model_id", "model_family", "cv_scheme", "metric", "notes"]).value.agg(["mean", "std"]).reset_index()
g = g.rename(columns={"mean": "value"}).assign(**rs, niveau="global", cv_repetition=-1, cv_fold=-1)
pd.concat([R, g])[R.columns].to_csv(TAB / "results.csv", index=False)

H = []
for (scheme, m, c), _ in M.groupby(keys):
    params = make_model(m).get_params(deep=False)
    for r, f in M.query("validation_strategy==@scheme and model_name==@m and preprocessing_config==@c")[["repeat_id", "fold_id"]].values:
        for k, v in params.items():
            if k != "estimators":
                H.append((GROUP_ID, m, r, f, k, str(v), scheme, c))
pd.DataFrame(H, columns=["binome_id", "model_id", "cv_repetition", "cv_fold", "hyperparameter", "value",
                         "cv_scheme", "preprocessing_config"]).to_csv(TAB / "hyperparameters.csv", index=False)

vers = {p: importlib.import_module(p).__version__ for p in ["sklearn", "numpy", "pandas", "scipy", "xgboost", "lightgbm"]}
times = [dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") for p in cv.CACHE.glob("*.pkl")]
pd.DataFrame([dict(binome_id=GROUP_ID, model_id=m, description=f"{c}: {o}", pipeline_hash="",
    library_versions=json.dumps(vers), start_time=min(times), end_time=max(times), git_commit="",
    notes="timestamps cover the whole batch") for m, c, o in experiments()]).to_csv(TAB / "experiments.csv", index=False)
save_json({"random_state": SEED, "python": platform.python_version(), "libraries": vers, "classes": CLASSES,
    "experiments": [{"model": m, "config": c, "options": o} for m, c, o in experiments()],
    "model_parameters": {m: {k: str(v) for k, v in make_model(m).get_params(deep=False).items()} for m in FAMILY}},
    "experiment_config.json")

# Best non-sensitivity configuration per strategy/model
main = A[~A.preprocessing_config.str.startswith("S1")]
best = main.loc[main.groupby(["validation_strategy", "model_name"]).macro_f1_mean.idxmax()]
best.sort_values(["validation_strategy", "macro_f1_mean"], ascending=[True, False]).to_csv(TAB / "best_per_model.csv", index=False)
order = ["stratified", "temporal", "group_sensor", "group_zone"]
pv = best.pivot(index="model_name", columns="validation_strategy", values="macro_f1_mean")[order].sort_values("temporal")
pv.plot.barh(figsize=(11, 8)); plt.xlabel("macro-F1 (mean of 5 folds)"); plt.title("Best configuration per model")
plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "cv_results_comparison.png", dpi=130); plt.close()
cfg = A[A.validation_strategy == "temporal"].pivot(index="model_name", columns="preprocessing_config", values="macro_f1_mean")
cfg.plot.bar(figsize=(14, 6)); plt.ylabel("macro-F1"); plt.title("Preprocessing configurations (temporal validation)")
plt.legend(ncol=3, fontsize=8); plt.tight_layout(); plt.savefig(FIG / "preprocessing_comparison.png", dpi=130); plt.close()

def confusion(rows, file, ncol):
    n = len(rows); fig, ax = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(4.2 * ncol, 3.8 * np.ceil(n / ncol)), squeeze=False)
    for a, r in zip(ax.flat, rows):
        x = P[(P.validation_strategy == r[0]) & (P.model_name == r[1]) & (P.preprocessing_config == r[2])]
        C = confusion_matrix(x.y_true, x.y_pred, labels=CLASSES, normalize="true")
        a.imshow(C, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5): a.text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if C[i,j] > .5 else "black")
        a.set_xticks(range(5), CLASSES, rotation=45, ha="right", fontsize=7); a.set_yticks(range(5), CLASSES, fontsize=7)
        a.set_title(f"{r[1]} | {r[2]} | {r[0]}", fontsize=8); a.set_xlabel("predicted", fontsize=7); a.set_ylabel("true", fontsize=7)
    for a in ax.flat[n:]: a.axis("off")
    plt.tight_layout(); plt.savefig(FIG / file, dpi=130); plt.close()

t = best[best.validation_strategy == "temporal"].sort_values("macro_f1_mean", ascending=False)
confusion([("temporal", r.model_name, r.preprocessing_config) for r in t.itertuples()], "confusion_matrix.png", 4)
confusion([(s, "logreg", "C5_features") for s in order], "confusion_matrix_logreg_by_strategy.png", 4)

print(pv.round(3).to_string())
tab = A.pivot(index=["model_name", "preprocessing_config"], columns="validation_strategy", values="macro_f1_mean")
print(tab.round(3).to_string())
x = best[best.validation_strategy == "temporal"].set_index("model_name")
print(x[["preprocessing_config", "balanced_accuracy_mean", "accuracy_mean", "weighted_f1_mean", "macro_f1_std", "train_time_sec_mean", "inference_time_sec_mean"]].round(3).to_string())
print(x[[f"f1_{c}" for c in CLASSES]].round(3).to_string())
