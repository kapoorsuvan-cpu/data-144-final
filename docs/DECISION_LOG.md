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

## 05 — Baselines completed; diagnose overfitting before tuning

All models used the same training rows and financial features plus four engineered
features. reports/baseline_scores.csv contains every score, and
baseline_fit_log.json records runtime, optimizer iterations, and warnings.

- Unconstrained tree: train AP 0.998637 vs validation AP 0.292071; train log loss
  0.017248 vs validation 9.543841. Nearly pure leaves memorize training examples
  and yield confidently wrong validation probabilities. Reject this complexity.
- Forest, 200 unrestricted trees: train AP 0.997679 vs validation 0.552574;
  train log loss 0.124345 vs validation 0.450214. Averaging helps substantially,
  but the gap motivates regularizing its constituent trees.
- Logistic regression C=1: validation AP 0.551763, log loss 0.436320. Its lower
  validation log loss than the baseline forest demonstrates the distinction
  between ranking and probability quality. Keep it as a serious candidate.
- Baseline forest and logistic AP are extremely close; this is not evidence of
  a meaningful forest advantage. Use the declared training-CV selection rule.
- Loss-budget results are in reports/loss_convergence.csv. Low-budget fits may
  legitimately warn about convergence; record them rather than suppressing them.
  Increasing iterations is to solve the training objective, not tune to test scores.

## 06 — Hyperparameter search specified before running it

Three identical group-safe CV folds inside training; no validation/test fitting.
22 candidates / 66 fold fits plus one full-training refit per model family.

| Model | Parameter values | Why change it? |
|---|---|---|
| Logistic | C = 0.01, 0.1, 1, 10 | Test stronger/weaker L2 penalties while holding optimization tolerance fixed |
| Tree | max_depth = 3, 6, 12 | Cap interactions to reduce observed memorization |
| Tree | min_samples_leaf = 10, 50 | Avoid tiny, extreme-probability leaves |
| Forest | max_depth = 8, 16, unlimited | Test complexity reduction against unrestricted structure |
| Forest | min_samples_leaf = 5, 20 | Smooth probabilities using more observations per leaf |
| Forest | max_features = sqrt, 0.5 | Trade individual-tree strength against inter-tree correlation |

Keep forest n_estimators=200 fixed for a manageable, reproducible search; this
project does not establish that 200 is optimal. Keep class_weight=None: we want
scores evaluated on the observed class mix. Do not use SMOTE or class weighting
without measuring the resulting calibration change. Explore recall through a
validation threshold and top-10% ranking instead. Record fold-level AP, ROC AUC,
negative log loss, training scores, standard deviations, parameters, and runtimes.
CV loss columns are NEGATIVE log loss because sklearn maximizes scorers; negate
them for interpretation. Highest mean CV AP wins; no test-driven revisions.
