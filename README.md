# Group 05 - Precision Agriculture Monitoring (Part 1)
Members: Benchenina Souhaib Meheni, Brahmi Abbes. Master 1 Computer Science, 2026-2027.

## Setup and run (Python 3.12)
    pip install -r requirements.txt
    python Source_Code/run_all.py
Cross-validation takes well over 30 minutes on one CPU core and resumes from `cv_cache/` if interrupted
(delete that folder to force a full re-run). Then open the two notebooks in `Source_Code/`.

- Input: `Data/precision_agriculture_dataset.csv` (unchanged original copy)
- Target: `environmental_condition` (5 classes); seed 42

## Execution order
1. `01_prepare_data.py` cleaning, quality and leakage checks
2. `02_eda.py` descriptive statistics and figures
3. `03_temporal_spatial.py` time axis, spatial diagnostics, ACF/PACF, drift, lead-lag
4. `temporal_features.py` past-only per-sensor features
5. `04_make_splits.py` development/gap/test and all folds
6. `05_run_cv.py` model and preprocessing comparison
7. `06_aggregate_results.py` 10x3 confirmation, tables and figures
8. `07_leakage_checks.py` mandatory leakage checks

`common.py` and `modeling.py` are helper modules.

## Folders
`Data/` datasets, splits, configurations, decisions. `Results/Tables/` statistics, metrics, predictions.
`Results/Figures/` plots. `Report/`, `Presentation/` deliverables.

## Choices to know about
- Irrigation columns are removed as target leakage.
- The label appears to follow rules on soil moisture, humidity and air temperature; they are kept, and
  experiment `S1_no_rule_vars` shows the effect of removing them.
- Sensor and zone folds are diagnostics, not spatial generalisation (`Data/spatial_group_decision.md`).
- No missing values exist, so the C2 imputation comparison was not run.
- Stratified comparison uses 5 folds (Step 11); 10x3 folds (Step 6) are saved and used to confirm leading models.
- Stacking has no C4 (clipping) run.
- The final test set has not been used by any model.
