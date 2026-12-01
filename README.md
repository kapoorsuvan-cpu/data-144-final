# Predicting Credit Card Default Risk Using Machine Learning

DATA 144 final project. Team as supplied: David Robertson, Hanspal Chaudhary,
Vishaan Joshi, Jackson Jiang, Aadi Agrawal, Sudan Kapoor.

**Question:** Can historical repayment behavior improve next-month default
ranking and identify defaults when a risk team can review only 10% of accounts?
The 10% capacity is a project scenario, not a measured bank requirement.

This is an educational retrospective study, not a lending system.

## Dataset first
UCI Default of Credit Card Clients: 30,000 accounts, 23 predictors, one identifier,
and a binary default label. Repayment histories cover April–September 2005 in
Taiwan. Monetary amounts are New Taiwan dollars. Source: Yeh, I. (2009),
[UCI dataset, DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0.
See [dataset documentation](docs/DATASET.md) and [decision log](docs/DECISION_LOG.md).

## Reproduce
Python 3.13 was used. Commands run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
python -m src.experiment baseline
python -m src.experiment tune
python -m src.experiment final
python -m src.reporting
pytest -q
```

The stages save machine-readable evidence as well as figures. Run stages in order;
final evaluation does not participate in tuning. The executed notebook in
`notebooks/` presents the same saved results with explanations. Re-running training
can take several minutes. Models are regenerated locally and excluded from Git.

## Start here

- [Executed project notebook](notebooks/credit_default_project.ipynb): dataset,
  preprocessing, actual code entry points, loss explanations, scores, and conclusions.
- [Detailed decision log](docs/DECISION_LOG.md): chronological choices, reasons,
  observed results, parameter changes, and final limitations.
- [Actual results](reports/RESULTS.md): final model, metric tradeoffs, uncertainty,
  and review-capacity interpretation.
- [Baseline screenshot](reports/screenshots/01_baseline.png),
  [loss screenshot](reports/screenshots/02_loss.png),
  [tuning screenshot](reports/screenshots/03_tuning.png),
  [final train/test screenshot](reports/screenshots/04_final.png).
- [All 22 CV candidates](reports/cv_results.csv) and
  [full final estimator parameters](reports/final_model_parameters.json).

Final choice: **random forest**, 200 trees, maximum depth 8, minimum leaf size 5,
50% of transformed features considered per split. Test AP **0.5517**, ROC AUC
**0.7827**, log loss **0.4292**. Reviewing 600 of 5,998 accounts finds **417 defaults**
(69.5% precision, 31.4% recall). The forest does not win every metric: baseline
logistic regression finds 422 defaults in its top 600. The frozen CV-AP choice is
retained, and the tradeoff is explicitly documented.

## Files and evidence

`src/data.py` downloads/audits data and freezes splits; `src/modeling.py` defines
preprocessing and metrics; `src/experiment.py` separates baselines, tuning, and
final evaluation. `reports/` includes full-precision scores, per-fold search results,
console logs, convergence diagnostics, predictions, and a run manifest. The source
workbook and processed CSVs are included under the dataset's CC BY 4.0 license;
they are public research data, not live bank records.

To regenerate the additional explanatory artifacts and notebook after training:

```bash
python -m src.loss_details
python -m src.reporting
python -m src.build_notebook
# Optional: browser installation is only needed for screenshot reproduction.
python -m playwright install chromium
python -m src.capture_evidence
```

Open `notebooks/credit_default_project.ipynb` with a kernel using this environment.
The notebook displays saved evidence by default; its clearly labeled rerun switch
executes the full pipeline. Screenshots capture the real locally rendered HTML
reports, not a terminal training interface. PNG charts are also saved separately
under `reports/figures/`.

The fitted joblib files are intentionally excluded from version control and the
submission archive; running the experiments regenerates them. The source commit
in the final run manifest is the pre-test selection commit; later commits add
interpretation and presentation artifacts without changing the selected model.

## Verification

Seven tests cover partition and CV group isolation, absence of ID/target/demographic
leakage, training-only scaling, unseen repayment categories, review-budget tie
handling, saved test metric consistency, selection consistency, and the loss
objective. The notebook executes successfully in the pinned Python environment.
Dependency versions are pinned in `requirements.txt`. All reported scores are
computed results; no fabricated experiments or student contribution claims.
