"""Generate and execute the submission notebook from the documented pipeline."""
import nbformat as nbf
from nbclient import NotebookClient
from src.data import ROOT


def main():
    nb = nbf.v4.new_notebook()
    cells = []
    def md(text): cells.append(nbf.v4.new_markdown_cell(text))
    def code(text): cells.append(nbf.v4.new_code_cell(text))
    md('''# Predicting Credit Card Default Risk Using Machine Learning
**DATA 144 — reproducible experiment and decision record**

Team names supplied for the project: David Robertson, Hanspal Chaudhary, Vishaan Joshi,
Jackson Jiang, Aadi Agrawal, Sudan Kapoor.

**Research question:** Can repayment history identify future defaults and prioritize a
limited review queue? Stakeholders are bank risk analysts and outreach teams. We model
a 10% review capacity as an illustrative constraint, not an actual bank policy.

This notebook was executed against the included results. It displays saved runs by
default; set `RUN_EXPERIMENTS=True` below to rerun the full pipeline. Detailed source
code lives in `src/`; every preprocessing, loss, tuning, and evaluation step is traceable.
The final slide deck and EDUC 244 paper are outside this code deliverable.''')
    code('''from pathlib import Path
import sys
import json
import pandas as pd
from IPython.display import display, Markdown, Image
ROOT = Path.cwd()
if not (ROOT / 'src').exists():
    ROOT = ROOT.parent
assert (ROOT / 'src').exists(), 'Run from the repository root or notebooks directory'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
R = ROOT / 'reports'
pd.set_option('display.max_columns', 12)
pd.set_option('display.float_format', lambda x: f'{x:.4f}')
RUN_EXPERIMENTS = False''')
    md('''## 1. Dataset definition before modeling
UCI Default of Credit Card Clients (Yeh, 2009), DOI
[10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0.
30,000 accounts; 23 raw predictors; repayment history April–September 2005 in Taiwan;
binary next-month default target. Amounts are NT dollars. `ID` is never predictive.

The source's PAY_0 is September, followed by PAY_2 through PAY_6 for August–April.
Undocumented values are preserved without inventing meanings. The full data dictionary
and handling decisions follow.''')
    code("display(Markdown((ROOT / 'docs/DATASET.md').read_text()))")
    md('''## 2. Reproduce the staged run (optional)
The order matters: data audit → baselines → CV tuning and a frozen selection → final
refit/test evaluation → report generation. This block invokes the exact implementation,
not an alternate abbreviated model. Repeating the experiment does not authorize changing
choices in response to the already-observed test set.''')
    code('''if RUN_EXPERIMENTS:
    from src.data import main as prepare
    from src.experiment import baseline, tune, final
    from src.reporting import main as report
    from src.loss_details import main as inspect_losses
    prepare()
    baseline()
    tune()
    final()
    report()
    inspect_losses()
else:
    print('Displaying the included actual experiment outputs; no models retrained.')''')
    md('''## 3. Cleaning and leakage checks
No missing values means no imputation. No outlier rows are discarded. Negative bills
are retained. Audit-only EDUCATION/MARRIAGE codes are consolidated as documented.
Identical financial profiles remain together, including conflicting labels. Demographic
fields are excluded from model inputs but retained for descriptive subgroup assessment.
One-hot status encoding and logistic scaling are fitted within each training fold.''')
    code('''from src.data import load, feature_frame
frame = load()
display(pd.Series(json.loads((R / 'data_audit.json').read_text()), name='audit'))
display(pd.read_csv(R / 'split_summary.csv'))
assert frame.groupby('group').split.nunique().max() == 1
features = feature_frame(frame)
assert not {'ID', 'default', 'SEX', 'AGE', 'EDUCATION', 'MARRIAGE'} & set(features)
display(features.head())
print('All rows retained; financial-profile groups do not cross partitions.')''')
    md(r'''## 4. What loss is minimized?
For an account with target $y$ and predicted default probability $p$:
$$\ell(y,p)=-[y\log p+(1-y)\log(1-p)].$$
The unweighted L2 logistic objective is
$$J(w,b)=\frac{1}{n}\sum_i\ell(y_i,\sigma(w^T x_i+b))+\frac{\|w\|_2^2}{2Cn}.$$
L-BFGS adjusts coefficients to reduce this objective; the intercept is unpenalized.
Smaller C strengthens regularization. Scaling improves the numerical conditioning of
this optimization. `max_iter=1500` permits convergence; it is not an epoch-based neural
network training schedule. The illustrative losses below are explanatory examples,
not fabricated experimental observations.''')
    code("display(pd.read_csv(R / 'illustrative_log_loss.csv'))")
    md('''### Optimizer convergence is different from generalization
Each row below is a fresh C=1 fit with an increasing iteration cap. The table records
actual iterations, training log loss, penalty, their sum, and validation log loss.
The full fit converged after 382 iterations. At cap=10 validation loss happened to be
lower than at convergence, even though the regularized training objective was higher.
We tune regularization using CV instead of treating test performance as an optimizer
stopping signal.''')
    code("display(pd.read_csv(R / 'loss_convergence.csv'))\ndisplay(Image(filename=str(R / 'figures/02_loss_and_regularization.png')))")
    md(r'''### Trees and forests use a different training criterion
A node's Gini impurity is $1-\sum_k p_k^2$. The greedy tree chooses a split with high
impurity reduction: parent impurity minus the sample-weighted child impurities.
This is local greedy search, not global log-loss minimization or gradient descent.
Forests train many bootstrapped, feature-randomized trees and average probabilities.

The next table is extracted from real fitted trees. The root split reduces Gini by
about 0.0433. The unrestricted tree grows to depth 40 and 2,616 leaves; the tuned tree
has depth 6 and 42 leaves. Restricting complexity stops later memorization even though
the initial split is the same.''')
    code("display(pd.read_csv(R / 'tree_impurity_examples.csv'))")
    md('''## 5. Baselines: observe the problem before changing parameters
Dummy class-prior probabilities contextualize performance; logistic regression offers
a regularized linear baseline; a single tree connects to the course; a random forest
adds ensemble averaging. The unrestricted tree nearly memorizes training and makes
confident validation mistakes. The forest reduces this problem but still overfits.
The baseline table's precision/recall/F1 use threshold 0.5; top-10% columns are separate.''')
    code("display(pd.read_csv(R / 'baseline_scores.csv'))\ndisplay(Image(filename=str(R / 'figures/01_baseline_generalization.png')))")
    md('''## 6. Adjustment: tune regularization and tree complexity
Logistic C: 0.01, 0.1, 1, 10. Tree depth: 3, 6, 12; leaf minimum: 10, 50.
Forest depth: 8, 16, unlimited; leaf minimum: 5, 20; feature subset: sqrt or 50%.
Keep forest size at 200 trees. These 22 candidates require 66 CV fits. The same three
group-safe folds are used for all candidates, and preprocessing is fitted anew per fold.

**Selection criterion:** highest mean cross-validation AP. AP summarizes ranking across
recall levels and is distinct from training loss, accuracy, and precision at a particular
review budget. Fold SDs are not confidence intervals. No test values select parameters.
`mean_test_*` in sklearn CV output means **CV held-out folds**, not the final test set.
Negative-log-loss columns must be negated to recover ordinary loss.''')
    code("display(pd.read_csv(R / 'cv_family_summary.csv'))\ndisplay(pd.read_csv(R / 'tuned_scores.csv'))\ndisplay(Image(filename=str(R / 'figures/03_cv_search.png')))")
    md('''### All candidates, including those that did not win
This is the full search ledger rather than just the winning settings. Compare training
and held-out scores to see when additional flexibility helps fitting but harms validation.''')
    code('''cv = pd.read_csv(R / 'cv_results.csv')
ledger = cv[['model', 'params', 'mean_train_ap', 'mean_test_ap', 'std_test_ap', 'mean_train_log_loss', 'mean_test_log_loss']].copy()
ledger['train_log_loss'] = -ledger.pop('mean_train_log_loss')
ledger['heldout_log_loss'] = -ledger.pop('mean_test_log_loss')
display(ledger)''')
    md('''## 7. Freeze the model and review policy
The selected forest uses max_depth=8, min_samples_leaf=5, max_features=0.5. The
validation ablation compares engineered vs raw financial features at the same settings.
The engineered features improve validation AP modestly but find only one more default
in the top-10% queue. This does not establish a universally optimal feature set.

A secondary threshold maximizes validation F2 (recall weighted more strongly). It is
not cost-optimal and need not meet the review budget. The main policy remains ranking
the top ceil(0.1*n) accounts, with stable input-order tie breaks.''')
    code("display(pd.read_csv(R / 'feature_ablation.csv'))\ndisplay(json.loads((R / 'selection.json').read_text()))")
    md('''## 8. Final test: interpret without retuning
The selected configuration is refitted on train+validation, then tested. Thus
`development_refit` is an in-sample score. The baseline test models were trained on
fewer rows; their differences from the final model include both tuning and more data.
The following findings include a metric where logistic regression beats the forest;
we do not change the frozen decision in response.''')
    code("display(Markdown((R / 'RESULTS.md').read_text()))\ndisplay(Image(filename=str(R / 'figures/04_final_pr_roc.png')))")
    code("display(pd.read_csv(R / 'threshold_test_scores.csv'))\ndisplay(Image(filename=str(R / 'figures/06_review_budget.png')))")
    md('''## 9. Probabilities, uncertainty, and limitations
Calibration is assessed rather than assumed. Cluster-bootstrap intervals condition on
this fitted model and resample financial-profile groups. They do not account for future
distribution shift or the uncertainty of the entire model search. Permutation importance
was computed on validation and is not causal. Subgroup metrics use the global review
queue; the oldest age band has too few examples for a stable conclusion.''')
    code("display(Image(filename=str(R / 'figures/05_calibration_confusion.png')))\ndisplay(pd.read_csv(R / 'test_cluster_bootstrap_ci.csv'))\ndisplay(pd.read_csv(R / 'subgroup_audit.csv'))\ndisplay(Image(filename=str(R / 'figures/07_permutation_importance.png')))")
    md('''## 10. Complete decision log and provenance
This contains the chronological reasoning for preprocessing, losses, models, adjustments,
and interpretation. See `reports/screenshots/` for actual browser captures of score tables.
The repository commit history separates protocol, data preparation, baselines, tuning,
test evaluation, and reporting. It does not claim contributions by particular students.''')
    code("display(Markdown((ROOT / 'docs/DECISION_LOG.md').read_text()))\ndisplay(json.loads((R / 'run_manifest.json').read_text()))")
    nb.cells = cells
    nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python', 'version': '3.13.0'}}
    path = ROOT / 'notebooks/credit_default_project.ipynb'
    NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbf.write(nb, path)
    print(f'Executed {len(cells)} cells: {path.name}')


if __name__ == '__main__':
    main()
