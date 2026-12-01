# Dataset definition and preprocessing contract

Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
Download: https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
Citation: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H . License: CC BY 4.0.

| Raw column | Meaning | Treatment |
|---|---|---|
| ID | Account identifier | Retain only for traceability; never a model input |
| default payment next month | Binary next-month default (1=yes) | Rename `default`; never a predictor |
| LIMIT_BAL | Credit limit in NT dollars | Numeric; must be positive |
| SEX | Source-coded 1=male, 2=female | Audit only; excluded from primary models |
| EDUCATION | 1=graduate, 2=university, 3=high school, 4=other | Audit only; 0/5/6 grouped into 4, preserving raw file |
| MARRIAGE | 1=married, 2=single, 3=other | Audit only; undocumented 0 grouped into 3 |
| AGE | Age in years | Audit only; excluded from primary models |
| PAY_0, PAY_2 … PAY_6 | September through April repayment status | One-hot categorical, including -2, -1, 0; do not invent meanings for undocumented -2/0 |
| BILL_AMT1 … BILL_AMT6 | September through April statement balance, NT dollars | Keep signed values; negative balances can represent credits |
| PAY_AMT1 … PAY_AMT6 | September through April payment amounts, NT dollars | Keep zero and large payments; not missing-value markers |

UCI documents -1 as duly paid and positive repayment-status values as months of
delay. It does not fully explain every observed code. One-hot encoding avoids
assuming that -2, -1, and 0 form a meaningful numeric progression. No unsupported
code labels are supplied. An observed-code frequency table is generated.

## Cleaning, with explicit limits

Read the workbook's second row as the header, strip column names, validate exact
columns, 30,000 rows, unique IDs, binary target, numeric types, no nulls, and positive
limits. Fail loudly if those assumptions change instead of silently dropping rows.
Export raw category frequencies, ranges, and duplicate counts. Do not impute when
there are no missing values. Do not remove outliers simply because they are large.
No winsorization or resampling is performed. All 30,000 rows remain.

Keep exact repeated financial profiles in the same partition using groups formed
from the 19 financial predictors, deliberately excluding demographics and target.
This is conservative: different people can have identical financial profiles.
Conflicting labels are retained; they demonstrate irreducible ambiguity. Grouping
prevents memorizing identical profiles across train/validation/test and CV folds.

## Features and transformations

Primary models use 19 financial predictors, excluding the four demographics.
Add four deterministic, row-local features: September balance / credit limit;
mean six-month balance / credit limit; count of months with positive delay; and
September minus April balance / credit limit. These are available before the
outcome, require no population statistics, and never reference the label. The
balance ratios describe billed balance relative to limit, not a complete measure
of credit utilization. Keep values above 1 and below 0.

Fit numeric StandardScaler only on training data for logistic regression. Apply
that fitted mean and standard deviation to validation/test. Trees do not require
scaling. OneHotEncoder(handle_unknown='ignore') learns categories on the training
partition only. All learned preprocessing lives inside sklearn Pipelines, so each
cross-validation fold learns it independently. An unrecognized future category
becomes an all-zero indicator block, a limitation to monitor.

## Splits

Seed 144. StratifiedGroupKFold with five folds holds out the first fold as test;
four folds of the remaining data hold out the first fold as validation. This gives
approximately 60% train / 20% validation / 20% test with groups intact. Save every
ID's assignment and actual class rates. Group constraints mean exact proportions
and perfect stratification are not guaranteed. This is a random account-level
retrospective assessment, not a future-time validation.
