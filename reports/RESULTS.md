# Actual results and interpretation

## Final choice
Selected **forest**, with `{"max_depth": 8, "max_features": 0.5, "min_samples_leaf": 5}`.
It won the predeclared mean training-CV AP comparison. The test set was not used
to choose its settings. See selection.json for the pre-test lock and run_manifest.json
for environment, data fingerprint, source commit, and execution timestamp.

| model    | params                                                                            |   CV train AP |   CV held-out AP |   Fold AP SD |   CV log loss |
|:---------|:----------------------------------------------------------------------------------|--------------:|-----------------:|-------------:|--------------:|
| forest   | {"model__max_depth": 8, "model__max_features": 0.5, "model__min_samples_leaf": 5} |        0.6974 |           0.5527 |       0.0043 |        0.4288 |
| logistic | {"model__C": 1}                                                                   |        0.5506 |           0.5321 |       0.0014 |        0.4390 |
| tree     | {"model__max_depth": 6, "model__min_samples_leaf": 50}                            |        0.5647 |           0.5155 |       0.0065 |        0.4434 |

CV folds share training data; their standard deviations are descriptive, not formal
confidence intervals or proof that one model significantly outperforms another.

## Held-out performance
| model             | split             |   accuracy |   average_precision |   log_loss |   precision_at_10pct |   recall_at_10pct |
|:------------------|:------------------|-----------:|--------------------:|-----------:|---------------------:|------------------:|
| selected_refit    | development_refit |     0.8353 |              0.6577 |     0.3909 |               0.7801 |            0.3527 |
| selected_refit    | test              |     0.8179 |              0.5517 |     0.4292 |               0.6950 |            0.3145 |
| baseline_dummy    | test              |     0.7789 |              0.2211 |     0.5283 |               0.2500 |            0.1131 |
| baseline_logistic | test              |     0.8199 |              0.5302 |     0.4428 |               0.7033 |            0.3183 |
| baseline_tree     | test              |     0.7352 |              0.2991 |     9.2618 |               0.3917 |            0.1772 |
| baseline_forest   | test              |     0.8101 |              0.5137 |     0.4530 |               0.6633 |            0.3002 |

Final test ROC AUC: **0.7827**. Precision at threshold 0.5:
**0.6726**; recall: **0.3439**; F1: **0.4551**;
Brier score: **0.1349**. Accuracy is contextualized by the roughly
77.9% always-no-default baseline. Development_refit is training+validation used
for the final fit, not an independent validation result. Baseline test models used
less training data, so their difference from the final model is not purely a
hyperparameter effect. Every number comes from executed code and saved CSVs.

The forest does not win every metric: baseline logistic regression finds **422**
defaults in its top 600 versus the selected forest's **417**, and has slightly
higher test accuracy. The forest has higher test AP and lower log loss. We retain
the pre-test CV choice; this observed tradeoff motivates a future, independently
validated study that selects directly for review capacity. It is not permission
to retune on this test set. Dummy probabilities are all tied: its observed top-10%
score is an input-order artifact, not a learned ranking or the expected random score.

## A review team can inspect 600 of 5,998 accounts
The model finds **417 of 1326 defaults** in the
highest-ranked **600** accounts: **69.50%**
precision, **31.45%** recall, **3.14×** lift.
Random selection would find about **132.6** defaults on
average. This is a retrospective ranking comparison, not a measured intervention
benefit. We do not know whether outreach would prevent any defaults.
A fixed fraction ranks each batch and does not imply a permanent score cutoff.
Ties use input order; accounts with tied risk are not meaningfully distinguished.

The alternative validation-F2 threshold is **0.120**;
see threshold_test_scores.csv. It emphasizes recall without specifying actual
business costs, and can flag far more than 10%. It was selected using a train-only
model and retained after refitting; probability shifts can change its behavior.
The top-10% policy remains the primary operational scenario.

## Feature engineering and explanation
| features                  |   average_precision |   log_loss |   precision_at_10pct |
|:--------------------------|--------------------:|-----------:|---------------------:|
| raw_financial             |              0.5655 |     0.4266 |               0.7309 |
| financial_plus_engineered |              0.5745 |     0.4219 |               0.7326 |

The ablation reuses selected hyperparameters and evaluates validation only. It
isolates feature inclusion at fixed settings; it does not establish a universally
best feature set. The declared main experiment retains engineered features.
Permutation importance is computed on validation, never used to retune the final
model. Correlated monthly features can share/substitute information, so importance
is predictive reliance, not causal influence or a reason to penalize a customer.

## Uncertainty and limitations
The 95% percentile intervals in test_cluster_bootstrap_ci.csv use 400 resamples of
financial-profile groups, recomputing each sample’s top-10% review set. They are
conditional on this fitted model and split; they exclude tuning and retraining
uncertainty and future distribution shifts. The subgroup table reports sex and
age-band differences under the GLOBAL top-10% policy. Small subgroups are unstable;
these descriptive diagnostics do not certify fairness. Demographic exclusion does
not remove proxies.

This dataset is from Taiwan in 2005. A random account split cannot demonstrate
performance on today's customers or future months. Before real use, obtain a
recent representative dataset, validate on later periods, assess calibration and
subgroup errors, define costs and outreach capacity with stakeholders, and test
whether interventions help. No monetary saving, causal effect, or deployment
readiness is claimed.
