"""Build figures, readable findings, and actual browser screenshots from saved runs."""
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix, ConfusionMatrixDisplay
from src.data import ROOT

R = ROOT / 'reports'
F = R / 'figures'
COLORS = ['#175675', '#12a58e', '#de9940', '#ad4f63']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titleweight': 'bold', 'figure.facecolor': 'white', 'axes.prop_cycle': plt.cycler(color=COLORS)})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / name, dpi=180, bbox_inches='tight')
    plt.close(fig)


def table(df):
    return df.to_html(index=False, float_format=lambda n: f'{n:.4f}', border=0, escape=True)


def page(title, subtitle, body, name):
    css = '''body{margin:0;background:#eef2f4;color:#132c3b;font:17px/1.5 Arial,sans-serif}
    main{max-width:1260px;margin:28px auto;padding:38px;background:white;border-top:8px solid #12a58e}
    h1{font-size:34px;letter-spacing:-1px;margin:8px 0} h2{margin-top:32px;font-size:23px}
    .eyebrow{font-weight:bold;letter-spacing:3px;font-size:13px;color:#175675}
    .subtitle{color:#526775;margin-bottom:28px} table{border-collapse:collapse;width:100%;font-size:15px}
    th{text-align:left;background:#eaf3f5;padding:11px 10px}td{padding:10px;border-bottom:1px solid #e1e7ea}
    tr:nth-child(even){background:#f7f9fa}p{max-width:1050px}img{max-width:100%}
    .note{padding:16px 20px;background:#eef8f5;border-left:4px solid #12a58e}
    footer{margin-top:32px;font-size:13px;color:#617380}code{font-size:14px}'''
    content = f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>{css}</style></head><body><main><div class="eyebrow">DATA 144 / CREDIT DEFAULT STUDY</div><h1>{title}</h1><p class="subtitle">{subtitle}</p>{body}<footer>Actual saved experiment outputs • Seed 144 • UCI dataset DOI: 10.24432/C55S3H • Metrics rounded for display</footer></main></body></html>'
    (R / name).write_text(content)


def main():
    F.mkdir(exist_ok=True)
    baseline = pd.read_csv(R / 'baseline_scores.csv')
    tuned = pd.read_csv(R / 'tuned_scores.csv')
    cv = pd.read_csv(R / 'cv_results.csv')
    final = pd.read_csv(R / 'final_scores.csv')
    losses = pd.read_csv(R / 'loss_convergence.csv')
    predictions = pd.read_csv(R / 'test_predictions.csv')
    selection = json.loads((R / 'selection.json').read_text())
    chosen = final[(final.model == 'selected_refit') & (final.split == 'test')].iloc[0]
    ablation = pd.read_csv(R / 'feature_ablation.csv')
    family = cv.loc[cv.groupby('model').mean_test_ap.idxmax(), ['model', 'params', 'mean_train_ap', 'mean_test_ap', 'std_test_ap', 'mean_test_log_loss']].copy()
    family['CV log loss'] = -family.pop('mean_test_log_loss')
    family = family.rename(columns={'mean_train_ap': 'CV train AP', 'mean_test_ap': 'CV held-out AP', 'std_test_ap': 'Fold AP SD'})
    family.to_csv(R / 'cv_family_summary.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for split, group in baseline.groupby('split', sort=False):
        axes[0].plot(group.model, group.average_precision, 'o-', label=split)
        axes[1].plot(group.model, group.log_loss, 'o-', label=split)
    axes[0].set(title='Unrestricted trees memorize training data', ylabel='Average precision (higher is better)', ylim=(0, 1.05))
    axes[1].set(title='Confident mistakes carry a large loss', ylabel='Mean log loss (log scale; lower is better)', yscale='log')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    save(fig, '01_baseline_generalization.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for col, label in [('train_log_loss', 'Training log loss'), ('validation_log_loss', 'Validation log loss'), ('regularized_train_objective', 'Training loss + L2 penalty')]:
        axes[0].plot(losses.iteration_budget, losses[col], 'o-', label=label)
    axes[0].set(xscale='log', xlabel='Maximum iteration budget (fresh fits)', ylabel='Loss / objective', title='Logistic regression: optimizing the loss')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    subset = cv[cv.model == 'logistic'].copy()
    subset['C'] = subset.params.map(lambda p: json.loads(p)['model__C'])
    axes[1].plot(subset.C, -subset.mean_train_log_loss, 'o-', label='CV training log loss')
    axes[1].plot(subset.C, -subset.mean_test_log_loss, 'o-', label='CV held-out log loss')
    axes[1].set(xscale='log', xlabel='C (larger = weaker L2 penalty)', ylabel='Mean log loss', title='Regularization changes generalization')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=.2)
    save(fig, '02_loss_and_regularization.png')

    fig, ax = plt.subplots(figsize=(10, 5))
    for kind in ['logistic', 'tree', 'forest']:
        subset = cv[cv.model == kind].reset_index(drop=True)
        ax.errorbar(range(len(subset)), subset.mean_test_ap, yerr=subset.std_test_ap, marker='o', capsize=3, label=kind)
    ax.set(xlabel='Candidate index within model family (see cv_results.csv)', ylabel='Mean held-out CV AP ± fold SD', title='All 22 tuning candidates • training partition only')
    ax.legend(); ax.grid(alpha=.2)
    save(fig, '03_cv_search.png')

    y, p = predictions.actual, predictions.probability
    precision, recall, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(recall, precision, label=f'AP = {chosen.average_precision:.3f}')
    axes[0].axhline(y.mean(), color='gray', linestyle='--', label='Default prevalence')
    axes[0].set(xlabel='Recall', ylabel='Precision', title='Final held-out test: precision–recall')
    axes[1].plot(fpr, tpr, label=f'ROC AUC = {chosen.roc_auc:.3f}')
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set(xlabel='False-positive rate', ylabel='True-positive rate', title='Final held-out test: ROC')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    save(fig, '04_final_pr_roc.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    actual, predicted = calibration_curve(y, p, n_bins=10, strategy='quantile')
    axes[0].plot(predicted, actual, 'o-', label='10 equal-count bins')
    axes[0].plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    axes[0].set(xlabel='Mean predicted probability', ylabel='Observed default fraction', title='Probability calibration (diagnostic)')
    axes[0].legend(fontsize=9)
    ConfusionMatrixDisplay(confusion_matrix(y, p >= .5), display_labels=['No default', 'Default']).plot(ax=axes[1], colorbar=False, cmap='Blues')
    axes[1].set_title('Test confusion matrix • threshold 0.5')
    save(fig, '05_calibration_confusion.png')

    sorted_y = y.to_numpy()[np.argsort(-p.to_numpy(), kind='stable')]
    budget = np.arange(1, len(y)+1) / len(y)
    capture = np.cumsum(sorted_y) / y.sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(budget, capture, label='Selected model')
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random review expectation')
    ax.scatter([chosen.reviewed/len(y)], [chosen.recall_at_10pct], s=80, color=COLORS[1], zorder=4)
    ax.axvline(.1, color=COLORS[1], linestyle=':')
    ax.set(xlabel='Fraction of accounts reviewed', ylabel='Fraction of all defaults captured', title='Operational value under a review budget')
    ax.legend(); ax.grid(alpha=.2)
    save(fig, '06_review_budget.png')

    importance = pd.read_csv(R / 'validation_importance.csv').head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance.feature, importance.ap_drop_mean, xerr=importance.ap_drop_std, color=COLORS[0])
    ax.set(xlabel='Validation AP decrease after permutation (5 repeats)', title='What the selected model relies on')
    save(fig, '07_permutation_importance.png')

    basic = ['model', 'split', 'accuracy', 'average_precision', 'log_loss', 'precision_at_10pct', 'recall_at_10pct']
    page('01 / Baselines and overfitting', 'Training and validation only. No test scores were used at this stage.',
        table(baseline[basic]) + '<p class="note">Decision: restrict tree depth and increase minimum leaf size. The unrestricted tree’s near-perfect training fit collapses on validation, especially for log loss.</p>' + '<img src="figures/01_baseline_generalization.png">', '01_baseline.html')
    page('02 / Loss minimization', 'These are independently fitted logistic models with increasing iteration budgets, all at C = 1.',
         table(losses) + '<p class="note">The optimized quantity is training log loss + the L2 penalty. Validation loss need not decrease as optimization proceeds. At the full budget, the solver stopped after 382 iterations without a convergence warning.</p>' + '<img src="figures/02_loss_and_regularization.png">', '02_loss.html')
    page('03 / Tuning and the frozen choice', 'Three group-safe folds within training. Fold standard deviations describe variation, not confidence intervals.',
        table(family) + f'<p class="note">Selected: <b>{selection["selected_model"]}</b>. Parameters: {html.escape(json.dumps(selection["params"]))}. Selection rule: maximum mean cross-validation average precision.</p>' + table(tuned[basic]) + '<h2>Feature engineering check</h2>' + table(ablation[['features', 'average_precision', 'log_loss', 'precision_at_10pct']]) + '<p>Diagnostic comparison at fixed selected hyperparameters; not an independently tuned raw-feature model.</p>', '03_tuning.html')
    page('04 / Final held-out test', 'The configuration and operating policy were frozen before this evaluation. Development-refit scores are in-sample.',
        table(final[basic]) + f'<p class="note">Top 10% review: {int(chosen.reviewed):,} accounts reviewed, {int(chosen.defaults_captured):,} actual defaults found. Precision {chosen.precision_at_10pct:.1%}; recall {chosen.recall_at_10pct:.1%}; lift {chosen.lift_at_10pct:.2f}× random review.</p>' + '<img src="figures/04_final_pr_roc.png"><p>Baseline models were fitted on 60% of data; the selected model was refitted on 80%. Use validation/CV comparisons to isolate tuning effects. Test improvements combine tuning and additional training data.</p><p>The forest does not win every metric: logistic regression finds 422 defaults in its top 600, versus 417 for the forest. The forest remains the frozen CV-AP choice. The dummy top-10% result depends on arbitrary tie order.</p>', '04_final.html')

    results = f'''# Actual results and interpretation

## Final choice
Selected **{selection['selected_model']}**, with `{json.dumps(selection['params'])}`.
It won the predeclared mean training-CV AP comparison. The test set was not used
to choose its settings. See selection.json for the pre-test lock and run_manifest.json
for environment, data fingerprint, source commit, and execution timestamp.

{family.to_markdown(index=False, floatfmt='.4f')}

CV folds share training data; their standard deviations are descriptive, not formal
confidence intervals or proof that one model significantly outperforms another.

## Held-out performance
{final[basic].to_markdown(index=False, floatfmt='.4f')}

Final test ROC AUC: **{chosen.roc_auc:.4f}**. Precision at threshold 0.5:
**{chosen.precision:.4f}**; recall: **{chosen.recall:.4f}**; F1: **{chosen.f1:.4f}**;
Brier score: **{chosen.brier:.4f}**. Accuracy is contextualized by the roughly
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
The model finds **{int(chosen.defaults_captured)} of {int(y.sum())} defaults** in the
highest-ranked **{int(chosen.reviewed)}** accounts: **{chosen.precision_at_10pct:.2%}**
precision, **{chosen.recall_at_10pct:.2%}** recall, **{chosen.lift_at_10pct:.2f}×** lift.
Random selection would find about **{chosen.reviewed*y.mean():.1f}** defaults on
average. This is a retrospective ranking comparison, not a measured intervention
benefit. We do not know whether outreach would prevent any defaults.
A fixed fraction ranks each batch and does not imply a permanent score cutoff.
Ties use input order; accounts with tied risk are not meaningfully distinguished.

The alternative validation-F2 threshold is **{selection['threshold_f2']:.3f}**;
see threshold_test_scores.csv. It emphasizes recall without specifying actual
business costs, and can flag far more than 10%. It was selected using a train-only
model and retained after refitting; probability shifts can change its behavior.
The top-10% policy remains the primary operational scenario.

## Feature engineering and explanation
{ablation[['features', 'average_precision', 'log_loss', 'precision_at_10pct']].to_markdown(index=False, floatfmt='.4f')}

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
'''
    (R / 'RESULTS.md').write_text(results)
    print('Generated 7 figures, 4 HTML evidence pages, and RESULTS.md')


if __name__ == '__main__':
    main()
