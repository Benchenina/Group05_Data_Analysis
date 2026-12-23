"""Phase 1, step 6: descriptive exploration (never used to fit model transforms)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples
from statsmodels.stats.outliers_influence import variance_inflation_factor
from common import *

raw = pd.read_csv(RAW)
dev_ids = raw.sort_values("timestamp").index[: int(len(raw) * (1 - TEST_FRAC)) - GAP]
dev = raw.loc[dev_ids]
num = [c for c in raw.select_dtypes("number").columns]
corr = raw[num].corr()
Z = StandardScaler().fit_transform(raw[num])
iso = IsolationForest(contamination=0.01, random_state=SEED).fit_predict(raw[num]) == -1
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01).fit_predict(Z) == -1
Zc = np.column_stack([np.ones(len(Z)), Z])
fam = {"air_temperature_c": "Atmospheric", "relative_humidity_pct": "Atmospheric", "timestamp": "Temporal",
       TARGET: "Target", "crop_type": "Crop", "growth_stage": "Crop"}
rows = []
for c in raw.columns:
    s = raw[c]
    isnum = c in num
    family = fam.get(c) or ("Soil" if c.startswith(("soil", "nitro", "phos", "potas")) else
              "Spatial" if c in META else "Irrigation" if c in LEAKAGE else
              "IoT" if c.startswith(("battery", "signal", "sensor")) else "Environmental")
    r = dict(variable=c, family=family, type="datetime" if c == "timestamp" else "id" if c == "sensor_node_id"
             else "numeric" if isnum else "categorical", n_total=len(s), n_missing=int(s.isna().sum()),
             pct_missing=100 * s.isna().mean(), n_unique=s.nunique(),
             n_duplicates_key=int(raw.duplicated(["timestamp", "sensor_node_id", "field_zone"]).sum()))
    notes = []
    if isnum:
        q1, med, q3 = s.quantile([.25, .5, .75]); iqr = q3 - q1
        oi = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum(); oz = (np.abs(stats.zscore(s)) > 3).sum()
        partner = corr[c].drop(c).abs().idxmax(); j = num.index(c) + 1
        r.update(min=s.min(), q1=q1, median=med, q3=q3, max=s.max(), mean=s.mean(), std=s.std(),
                 skewness=s.skew(), kurtosis=s.kurt(), iqr=iqr, n_out_iqr=oi, pct_out_iqr=100 * oi / len(s),
                 n_out_z=oz, pct_out_z=100 * oz / len(s), n_out_if=iso.sum(), pct_out_if=100 * iso.mean(),
                 n_out_lof=lof.sum(), pct_out_lof=100 * lof.mean(), max_abs_corr=abs(corr.loc[c, partner]),
                 corr_partner=partner, vif=variance_inflation_factor(Zc, j))
        f, p = stats.f_oneway(*[g[c].values for _, g in dev.groupby(TARGET)])
        r.update(target_assoc=f"anova_F={f:.1f}", target_pval=p)
        groups = [g[c] for _, g in dev.groupby(TARGET)]
        fisher = sum(len(g) * (g.mean() - dev[c].mean()) ** 2 for g in groups) / sum(len(g) * g.var() for g in groups)
        notes.append(f"Fisher ratio={fisher:.3f}; IF/LOF counts are row-level")
        if abs(corr.loc[c, partner]) > 0.9: notes.append(f"collinear with {partner}")
    else:
        r["modalities"] = s.nunique()
        if c not in ("timestamp", TARGET):
            chi, p, *_ = stats.chi2_contingency(pd.crosstab(dev[c], dev[TARGET]))
            r.update(target_assoc=f"chi2={chi:.1f}", target_pval=p)
    if c in LEAKAGE: notes.insert(0, "LEAKAGE: removed")
    if c in RULE_VARS: notes.insert(0, "label appears rule-derived from this variable")
    r["notes"] = "; ".join(notes)
    rows.append(r)
pd.DataFrame(rows).to_csv(TAB / "Exploratory_Data.csv", index=False)

def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.close()

raw[num].hist(bins=30, figsize=(14, 12)); save("histograms.png")
fig, ax = plt.subplots(6, 5, figsize=(14, 13))
for a, c in zip(ax.flat, num): a.boxplot(raw[c]); a.set_title(c, fontsize=8)
for a in ax.flat[len(num):]: a.axis("off")
save("boxplots.png")
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a, m in zip(ax, ["pearson", "spearman"]):
    sns.heatmap(raw[num].corr(m), cmap="coolwarm", center=0, ax=a); a.set_title(m); a.tick_params(labelsize=6)
save("correlations.png")
plt.figure(figsize=(8, 4)); vc = raw[TARGET].value_counts(); plt.bar(vc.index, vc.values)
for i, v in enumerate(vc.values): plt.text(i, v, f"{100*v/len(raw):.1f}%", ha="center", va="bottom")
plt.title("Target class distribution"); save("class_distribution.png")
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for a, c in zip(ax.flat, CATEG + ["field_zone", "irrigation_status"]): raw[c].value_counts().plot.bar(ax=a, title=c)
ax.flat[-1].axis("off"); save("categorical_barplots.png")
feats = [c for c in num if c not in LEAKAGE + META]
Xs = StandardScaler().fit_transform(dev[feats]); P = PCA(2, random_state=SEED).fit_transform(Xs)
plt.figure(figsize=(8, 6))
for k in CLASSES:
    m = (dev[TARGET] == k).values; plt.scatter(P[m, 0], P[m, 1], s=4, alpha=.4, label=k)
plt.legend(); plt.title("PCA of retained numeric variables (development)"); save("pca_classes.png")
sil = silhouette_samples(Xs, dev[TARGET])
pd.DataFrame({"class": CLASSES, "mean_silhouette": [sil[(dev[TARGET] == k).values].mean() for k in CLASSES]}
             ).to_csv(TAB / "class_separability.csv", index=False)
print("EDA done; highly correlated:", [(a, b) for i, a in enumerate(num) for b in num[i+1:] if abs(corr.loc[a, b]) > .9])
