# Dataset guide

## Source and grain
`dataset_grupo_22.csv` is the supplied group-22 curated subset. Assignment describes one patient profile per row, 2,000 records and three diagnostic classes. The assignment describes a consolidated medical warehouse and screening programs, but no original source URL, collection dates, identifiers, transformation log, or split is provided. Independence of patient profiles is unverified.

## Initial inventory (2026-10-06)
- 2,000 rows × 35 columns; 33 supplied predictors plus 2 targets.
- Comma-delimited CSV; numeric values use decimal points. Pandas infers 22 numeric columns and 13 string columns (including the targets).
- No parser-recognized missing cells, exact duplicate rows, or missing target values.
- `target_class`: DI_HY 1,798 (89.90%), HT 117 (5.85%), DI_HT 85 (4.25%). Code meanings not supplied; retain literal labels.
- `target_regression`: continuous laboratory measurement; name and unit unspecified. Range 70–300; mean 135.9916, median 134, standard deviation 41.2541.
- `calcium_baseline` constant at 9.42; `systolic_index` duplicates systolic_bp; age_normalized appears to duplicate age's information. Investigate ldl_alternative rather than dropping by its matching marginal summary.
- Raw CSV SHA-256: `38bbc572114bf3967a0773771a5792021df5a1621b731da162d33e9c6798d1bd`.

## Target rules
Regression predicts target_regression; classification predicts the existing three-label target_class. Do not manufacture binary classes or rename diagnosis codes without a key. Exclude both targets from either feature matrix. Current EDA uses all supplied rows; there is no untouched test set yet.

Detailed field dictionary, quality evidence, cleaning choices, and target associations will be added after notebook execution. Preserve original files unchanged.

## Long-decimal band in the minority records (established 2026-12-17, Task 6)
This extends the decimal-precision artefact of `docs/eda_findings.md` §6. Here "long-decimal" means more than 4 decimal places.
- In `salt_intake`, `ldl`, `alcohol_intake`, `diastolic_bp`, `systolic_bp`, `hdl` and `heart_rate`, 94–100% of the `HT` and `DI_HT` values are long-decimal, against 5–6% of the `DI_HY` values.
- Every `HT` (117) and `DI_HT` (85) record has at least one such value. Only 100 of the 1,798 `DI_HY` records do.
- The long-decimal values sit in a very narrow band at the common median (for example, `systolic_bp` from 132.49 to 136.91). Their standard deviation is 2–4% of that of `DI_HY`.
- They repeat. `HT` has only 38 distinct combinations of the seven columns and `DI_HT` only 35, against 1,744 for `DI_HY`. 73 `DI_HY` records repeat a minority combination exactly. The values look imputed or generated, not measured.
- Weaker versions of the same signature:
  - `sleep_hours`, `cholesterol` and `triglycerides`: 67–100% long-decimal in the minority classes, 3–6% in `DI_HY`;
  - `HbA1c_level` has the reverse pattern (72% in `DI_HY`, 17–19% in the minority classes);
  - `crp_level`, `homocysteine_level` and `plasma_value` have equal precision in every class.
- With the 75/25 stratified split of seed 22, the test set is not independent for the minority classes: 24 of the 29 `HT` and 12 of the 21 `DI_HT` test records repeat a training combination of the same class.
- Consequence: flexible models can learn the band instead of the class. The Task 6 GAM misclassifies 75 of the 80 long-decimal `DI_HY` training records. Linear models cannot use a band in the middle of the range.

## Correlation structure seen by PCA (established 2026-12-17, Task 9)

- On the 39 standardized columns of the 29 candidate variables (training set), the eigenvalues are almost flat:
  the first component explains 6.5% and 90% needs 28 components.
- Every pair of columns with |r| >= 0.3 is either a variable and its discretization or two categories of the same
  variable. Among the 721 pairs from different variables, the largest is `crp_level` / `bmi_level_Underweight`,
  r = -0.215.
- With `systolic_index` and `age_normalized` added back, PCA finds two eigenvalues equal to zero. `ldl_alternative`
  is not detected, because a row permutation is uncorrelated with the original.
