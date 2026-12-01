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
