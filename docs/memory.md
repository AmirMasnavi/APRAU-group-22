# Project memory

Last updated: 2026-10-06 (Europe/Lisbon)

## Current status

Documentation bootstrap committed. Draft EDA notebook and builder created, but execution failed before any analysis cells ran: sandbox disallowed the local Jupyter kernel socket. No reports generated. User then requested creating a PUBLIC repository and pushing current files immediately. Original source files preserved. Public repository created and visibility verified: https://github.com/AmirMasnavi/APRAU-group-22. Draft committed as c04e790; publishing the current main branch next.

## User preferences and scope

Casual initial EDA, concise chat, thorough checks. Notebook code sandwiched between intent and findings markdown; final consolidated conclusion. Create docs first and commit before EDA. Latest instruction overrides the original private preference: create a PUBLIC repository and push current work immediately. EDA execution and independent review are pending; draft publication is not completed EDA.

## Confirmed facts and decisions

- Course assignment is APRAU 2026/2027, group dataset 22; workspace spelling APREU does not change assignment naming.
- 2,000 × 35 dataset; no missing values or exact duplicate rows; severe class imbalance.
- Targets already exist: target_regression and target_class. Literal class meanings and biomarker units remain unknown.
- Preserve raw source files; perform cleaning in copies; exclude both targets from predictors.
- Use the user's hockey repository as structural inspiration only.
- GitHub CLI works with system/keychain access; sandbox-only check incorrectly reported invalid authentication.

## Pending questions

Teacher's code key, regression biomarker name/units, feature provenance/timing, profile independence, group details, PL teacher GitHub username, exact intermediate scope.

## Next steps

1. Complete the current main-branch push to the verified PUBLIC repository: https://github.com/AmirMasnavi/APRAU-group-22.
2. On resuming EDA, execute the notebook with local kernel access and update data.md with generated evidence.
3. Obtain independent review, implement sensible changes, rerun verification and commit completed milestones.

## Validation

Initial CSV SHA-256 recorded in data.md; assignment text read in full. Draft notebook format and builder syntax validated; no notebook cells executed and no models trained. Independent review remains pending.

## 2026-10-19 — Regression notebook (Parte 2)

- Created `notebooks/02_regression.ipynb` via `scripts/build_regression.py` (+ `scripts/regression_findings.py` with findings texts written from executed outputs). Executed with no errors; every code cell sandwiched by intent/findings markdown. Based on EDA_version2, slides T2 (ISLP ch.3) and the Boston Housing class example.
- Protocol: drop calcium_baseline/systolic_index/age_normalized; ordinal/binary/one-hot encoding (31 features); holdout 70/30 seed 22; selection by 5-fold CV on train only; test used once; mean baseline; both targets excluded.
- Results (test): baseline RMSE 41.02; simple `bmi` R² −0.002, MAE 34.18, RMSE 40.95; multiple (forward, 8 feats: bmi, age, HbA1c_level, blood_pressure, cholesterol, salt_intake, smoking, physical_activity) R² 0.001, MAE 34.00, RMSE 40.89; all 31 feats R² −0.021 (overfit). Bootstrap IC95% of RMSE diff (multiple−baseline) [−0.62, 0.40] includes 0 → no practical predictive value.
- Added scipy, scikit-learn, statsmodels to requirements.txt. Not committed yet.
- Open: ask teacher whether target_class may be a regression predictor. Independent review of this notebook pending.

## 2026-10-21 — Regression notebook reformulated (EDA_version3 style)

- Each step: explanation (what/why) → code → "Conclusões" with justification. Added: R²=r² ceiling from EDA, 500-noise-feature control (TP2), real-vs-predicted plots (PL2), polynomial degree search, incremental build 1→18 features, all 2/3-combos of top-12, clinical groups, all-features overfitting, bmi+bmi_level collinearity demo, target-shape check (97.9% in 70–200, near-uniform; >200 mostly DI_HT).
- Chosen: simple `bmi` (test R² −0.002, MAE 34.18, RMSE 40.95); multiple = incremental 7 feats (bmi, age, smoking, salt_intake, triglycerides, physical_activity, HbA1c_level): test R² 0.005, MAE 34.11, RMSE 40.81; baseline RMSE 41.02. All bootstrap CIs vs baseline include 0.
- Seed kept at 22 (project rule) although EDA_version3 uses 22 — group should align.

## 2026-10-22 — Classification notebook (Parte 3)

- Created `notebooks/03_classification.ipynb` via `scripts/build_classification.py` + `scripts/classification_findings.py` (same explain→code→conclusions style). Based on slides docs/theory_lessons/T3 & T4 and class notebooks TP3/TP4/bootstrap OOB.
- Same prep as regression (31 feats, both targets excluded). Models: LR multinomial and LDA, each default and imbalance-adjusted (class_weight='balanced' / priors=[1/3]*3), StandardScaler in pipeline. Primary metric macro-F1 + balanced accuracy + per-class recall.
- Key results (10-fold strat.): LR default recall DI_HT 0.07, LDA 0.19; LDA default best macro-F1 0.645 (p=0.043 vs LR); weighted: LR bal_acc 0.714 vs LDA 0.686 (n.s.). LDA assumptions violated (Shapiro, Levene). Recommended: LDA (equal priors for screening).
- Variance: holdout dp 0.02–0.036 (100 seeds); k-fold estimate dp 0.004–0.011; LOOCV deterministic; bootstrap OOB pessimistic (~63% distinct). k effect: between-fold dp rises with k, estimate dp falls; recommend 10-fold for Part 4.
- Not committed.

## 2026-10-28 — Regression updated for final EDA (01_EDA)

- `ldl_alternative` added to DROP_EDA in `scripts/build_regression.py` (EDA decided to remove it: values of `ldl` permuted across rows). Now 30 candidate features (17 continuous). Rebuilt `notebooks/02_regression.ipynb`; texts in `scripts/regression_findings.py` updated.
- Chosen models and their test results unchanged (ldl_alternative was never selected). Changed: all-features model (train R² 0.0370, CV RMSE 41.79, test RMSE 41.26), lipid group, and "all continuous" group now marginally beats baseline (41.373 vs 41.385).
- OPEN: docs/agent.md now says seed 22 (commit 0a59270), but regression and classification builders still use SEED = 22. Group must decide; switching regression to 22 changes the chosen simple feature (bmi → HbA1c_level) and requires rewriting texts.

## 2026-10-28 — Classification updated (PT + EN)

- `ldl_alternative` removed (30 features) in `build_classification.py` / `_en.py`; all references to slides/class exercises removed from notebook texts (only ISLP and scikit-learn docs remain as references). Both notebooks rebuilt, no errors; findings texts rewritten with new numbers.
- Key changes: LDA vs Logistic (unadjusted) macro-F1 now +0.047, p = 0.054 (was 0.043 → now borderline, not significant); with adjustment LDA wins macro-F1 in 6/6 methods (incl. LOOCV). Recommendation unchanged: LDA (equal priors for screening). LOOCV timings vary between runs, so texts use approximate values.

## 2026-10-31 — Merged notebooks built, pipelines removed

- **`notebooks/00_trabalho_completo.ipynb` and `00_trabalho_completo_en.ipynb`** are the deliverable: all four
  parts in assignment order, 233 cells, 79 code cells, sections numbered **continuously 0–26** (Part 1 keeps
  0–4, Part 2 is 5–9, Part 3 is 10–15, Part 4 is 16–26). Every cross-reference in the text was remapped to that
  numbering; references to the *assignment's own* section numbers were left untouched.
- The four standalone notebooks keep their own 1..N numbering and are still the place to edit. **Rebuild the
  merged ones from them** with the scripts pattern in the 2026-10-31 session (renumber headings, remap refs,
  add cover + 3 bridge cells).
- **`make_pipeline` was removed from `02_regression` and `03_classification`** (user instruction). Replaced by
  explicit loops over the splitters: `fit_linear`/`cv_scores` in regression, `ajustar`/`prever_por_cv`/
  `pontuacoes_por_fold` in classification. **All outputs stayed numerically identical** except the LOOCV
  wall-clock times, which rose (the old `cross_val_predict(n_jobs=-1)` was parallel, the manual loop is serial).
- **LOOCV times are the only number in the merged notebooks that changes between runs**, and they are quoted in
  three places in Part 3: the results table of section 12.4, the bullet right under it, and the "Computational
  cost (LOOCV)" row of section 15.1. **Re-check those three after every re-execution.** Measured so far:
  14/9/18/8 s, then 64/12/79/12 s (PT) and 69/12/83/11 s (EN) on a busier machine. The absolute values are
  machine-dependent; the stable fact is the **ratio**, LDA about 5 to 8 times faster than Logistic, and the text
  now states the ratio alongside the seconds.
- The merged notebooks were renamed by the user to `00_trabalho_1.ipynb` (PT) and `00_assignment_1.ipynb` (EN).
- `02_regression_en.ipynb` was created (it did not exist before); it reproduces the PT numbers exactly.
- Seed is 22 everywhere (`SEED` in parts 2–3, `RANDOM_STATE` in parts 1 and 4).

## 2026-11-17 — Feature selection rewritten around the one-standard-error rule

- After the assessment, the professor asked for the **1-SE rule** to pick C with the fewest predictors.
  Section 23 of both merged notebooks was rewritten around it (Lasso only, 30-point path). See
  `docs/feature_selection.md` §8 for the numbers. **My earlier advice to avoid the rule because it is
  not in the slides is void — do not revert it.**
- The old §23 (two cut points chosen by eye, 11/15/29 variables, three penalties each) is **gone**.
  The claim "reducing to 15 variables improves the F1" was based on a **selection-biased CV estimate**
  and is also gone; the section now leads with the **test set**.
- **`class_weight='balanced'` cannot be combined with the Lasso path.** Re-tested 2026-11-17 with
  max_iter up to 300000 and tol up to 1e-2: **8 of 8 failed to converge**, on top of the earlier 12.
  Total 20/20. Balancing stays confined to §24 with `lbfgs`/L2. Do not try again.
- The standalone `05_feature_selection*.ipynb` were **not** updated and still contain the old §8
  (two cut points). They are out of sync with the merged notebooks.

## 2026-12-17 — Task 6 (GAM) notebook

- **`notebooks/06_gam_en.ipynb`** (English, 53 cells) answers Task 6 of assignment v2.0. The v2.0 PDF is not in the repo; the repo only has `Trabalho_APRAU_2026_27_step1.pdf`.
  - It uses the 27 variables of the Task 5 one-standard-error rule, with `age` and `heart_rate` removed.
  - The 75/25 stratified split with seed 22 is the same as in Part 4.
  - Model: `pygam` `LogisticGAM` with balanced weights. λ is chosen per class by 5-fold CV on AP over `logspace(-1, 4, 11)`, admissible only without divergence: DI_HY 31.6, HT 10, DI_HT 316.
- **6.1:** DI_HT vs rest is the selected hypothesis, with the lowest CV AP (0.467).
- **6.2:**
  - The non-linearity test is ΔAIC > 2 on an *unweighted* refit; the weighted AIC is inflated.
  - Results: 6 non-linear (the band columns), 3 linear (`HbA1c_level`, `crp_level`, `triglycerides`), 6 with no evidence, and only `education_level` among the categoricals.
- **6.3:**
  - The GAM beats Logistic Regression: CV ROC AUC 0.963 vs 0.848; on the test set it finds 20/21 DI_HT with 35 false alarms, against 14/21 with 73.
  - The gain comes from the long-decimal band (see `docs/data.md`). Splines on the six band columns alone reproduce it, and no part of it could be attributed to a genuine non-linear effect.
  - Paired comparisons use the corrected resampled t-test.
- **requirements:** `pygam==0.12.0` requires `scipy<1.17`, so scipy is pinned to 1.16.3.
  - The notebook was also run with scipy 1.18.1: the outputs were identical except pygam's approximate p-values for a few categorical terms (third decimal).
  - The other notebooks were not re-run with 1.16.3.
- **Run:** `cd notebooks && jupyter nbconvert --to notebook --execute --inplace 06_gam_en.ipynb`, about 10 minutes.
- **Next steps for Tasks 7, 8 and 10:** remove `salt_intake`, `ldl`, `alcohol_intake`, `diastolic_bp`, `systolic_bp` and `hdl` as a sensitivity check, and inspect how the long-decimal records are classified. Task 11 should report both GAM versions.

## 2026-12-17 — Task 9 (PCA) notebook

- **`notebooks/09_pca_en.ipynb`** (English, 46 cells) answers Task 9 of assignment v2.0.
  - 9.1 and 9.2: PCA on the 29 candidate variables of Part 4 (39 encoded columns), standardized and fitted on the
    training set only. Parallel analysis (200 shuffles, 95th percentile) keeps **15 components, 60.5%** of the
    variance. Kaiser gives 18, 80% gives 23, 90% gives 28; the scree plot has no usable elbow.
  - 9.3: the models are retrained on the PCA of the **27 variables of Task 5** (37 columns), where parallel analysis
    again keeps 15 components. The two best models by CV macro F1 on the 27 variables are the Random Forest
    (0.856, the final Task 7 configuration: 500 trees, `max_features='sqrt'`, `min_samples_leaf=1`) and the SVM (0.817); the GAM (0.763) and Logistic
    Regression are included as controls.
- **Results:**
  - The first components are the encoding: each variable with its discretization (`bmi`/`bmi_level`, `age`/`age_level`,
    `ldl`/`high_ldl_cholesterol`) and categories of the same variable. No pair of different variables reaches
    |r| = 0.3.
  - `HbA1c_level` keeps only 32.0% of its variance in the 15 components (7th lowest of 39).
  - Test macro F1, retuned with the same grid on both inputs: RF 0.776 on the variables vs 0.677 on 15 components;
    SVM 0.729 vs 0.691; GAM 0.776 vs 0.597. With all components, LR and SVM give identical predictions (rotation),
    while RF and GAM still lose. No model improves with PCA. Paired CV (same folds, corrected t-test): the loss is
    significant for RF (p 0.016), GAM and LR, but not for the retuned SVM (3 of 5 folds, p 0.41). On the test set
    McNemar is significant only for GAM and LR.
  - With the six band columns removed on both sides, PCA still costs RF 0.13 CV macro F1, so the loss is not the
    artefact.
- **Run:** `cd notebooks && python` with `nbclient` (`nbconvert` is not installed in `.venv`), about 3.5 minutes.
  Outputs are deterministic across reruns.
