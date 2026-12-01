# Design and experiment decision log

Entries describe actual stages; results are linked after execution. Dates are the
user's local project date, 2026-11-30. No invented human contributions or trials.

## 01 — Before observing model scores: define the problem and protocol

- Stakeholders: bank risk analysts and customer outreach teams.
- Model output: next-month default score; operational scenario: rank accounts and
  review the top 10%. This does not estimate financial savings or prescribe credit denial.
- Hold out test data until all model and policy choices are written to a selection
  artifact. Never adjust settings in response to a test score.
- Primary selection metric: cross-validated average precision (AP), a summary of
  precision–recall across thresholds. Imbalance makes accuracy alone misleading.
- Report ROC AUC, accuracy, precision, recall, F1, log loss, Brier score, and
  precision/recall/lift at 10%. AP is not the trapezoidal PR area.
- Baselines: constant-prior dummy, L2 logistic regression (C=1), unconstrained
  decision tree, and unconstrained random forest (200 trees). A large training /
  validation gap will motivate controlling tree complexity.
- Train each baseline on train only. Tune with three-fold stratified group CV on
  train only. Select the largest mean CV AP among all tuned candidates. The
  independent validation set supports policy exploration and an engineering
  ablation; it is not a second test set.
- Final policy: rank the top ceil(0.1*n) accounts, with stable input-order tie breaks.
  Also show 0.5 classification and a validation-selected F2 threshold; the latter
  weights recall more strongly but is not an economically optimal cutoff.
- Refit the chosen configuration on train+validation once, then evaluate test.
  Baseline test scores may be reported retrospectively, never used for selection.

## 02 — Preprocessing and course alignment

See DATASET.md for per-column cleaning, grouping, feature construction, encoding,
and scaling. Avoid demographics in primary prediction, retain them for a limited
subgroup diagnostic. Exclusion does not guarantee fairness because financial
variables may be proxies. Group CV, decision trees, and ensembles align with the
provided course outline. Logistic regression supplies an interpretable statistical
baseline. Neural networks and clustering are not needed to answer this question.

## 03 — Loss functions and optimization (planned before fitting)

For binary outcome y and probability p, individual log loss is
`-[y*log(p) + (1-y)*log(1-p)]`. Mean loss punishes confident wrong predictions;
lower is better. An accuracy score hides these probability errors.

Unweighted sklearn L2 logistic regression minimizes mean log loss plus
`||w||² / (2*C*n_train)` (intercept unpenalized). L-BFGS iteratively adjusts weights
to reduce this objective. C is inverse regularization strength: smaller C penalizes
large weights more strongly. Standardizing monetary features improves optimization
conditioning. max_iter is a convergence cap, not a desired complexity setting.
Record n_iter_ and convergence warnings. An iteration-budget experiment fits fresh
models at increasing caps and plots train/validation log loss and the regularized
training objective; it is not a trace of one optimizer run.

A decision tree greedily chooses splits that reduce sample-weighted Gini impurity,
`Gini = 1 - sum_k(p_k²)`. It does NOT globally minimize binary log loss and does NOT
use gradient descent. Its leaf class frequencies produce probabilities. An
unrestricted tree can reach pure leaves and overfit, producing extreme, badly
calibrated probabilities. sklearn clips probabilities numerically for log loss.

A random forest fits bootstrapped trees with random feature subsets and averages
leaf probabilities. Each tree uses Gini; the forest has no shared gradient-descent
loss. Averaging reduces variance; depth and leaf size control individual trees.
More trees stabilize averaging but do not repair overly complex trees by themselves.

Training objectives, model selection, and operating policy are distinct: log loss
and Gini fit models; CV AP selects a ranking model; the review budget selects accounts.
Thus the model with the lowest log loss need not win on AP. Report this tradeoff
explicitly. Brier score is mean squared probability error, another lower-is-better
calibration-sensitive metric. Calibration plots are diagnostic, not proof of calibration.

References:
- https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- https://scikit-learn.org/stable/modules/tree.html#classification-criteria
- https://scikit-learn.org/stable/modules/ensemble.html#forest
- https://scikit-learn.org/stable/modules/model_evaluation.html#log-loss

## 04 — Completed data audit and preprocessing

Actual workbook: 30,000 rows, 6,636 defaults (22.12%), zero missing cells.
No imputation or row deletion was needed. 345 EDUCATION values (0/5/6) were
combined with other=4, and 54 MARRIAGE values (0) with other=3. Those columns
remain audit-only. Retained 3,932 negative bill entries rather than incorrectly
replacing them with zero. Raw data and pre-cleaning frequencies are preserved.

Found 817 repeated financial profiles beyond the first occurrence and 85 groups
with conflicting outcomes. Assigned identical financial profiles to one partition.
Actual sizes: train 17,988 (22.1036% default), validation 6,014 (22.1816%), test
5,998 (22.1074%). These counts are structural checks, not test model results.
See reports/data_audit.json, raw_category_counts.csv, raw_descriptives.csv,
split_summary.csv, and data/processed/splits.csv. The workbook SHA-256 is recorded.
