"""Download the cited UCI workbook, audit it, and freeze group-safe splits."""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import requests
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 144
PAY = ['PAY_0'] + [f'PAY_{i}' for i in range(2, 7)]
MONEY = ['LIMIT_BAL'] + [f'{p}{i}' for p in ['BILL_AMT', 'PAY_AMT'] for i in range(1, 7)]
FINANCIAL = MONEY + PAY
DEMOGRAPHICS = ['SEX', 'EDUCATION', 'MARRIAGE', 'AGE']
URL = 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def validate(df):
    expected = {'ID', 'default', *FINANCIAL, *DEMOGRAPHICS}
    assert set(df.columns) == expected, 'Unexpected schema'
    assert len(df) == 30000, 'Unexpected row count'
    assert df.ID.is_unique, 'IDs must be unique'
    assert not df.isna().any().any(), 'Unexpected missing values'
    assert set(df.default.unique()) == {0, 1}, 'Invalid target'
    assert all(pd.api.types.is_numeric_dtype(df[c]) for c in df), 'Non-numeric data'
    assert (df.LIMIT_BAL > 0).all(), 'Nonpositive limits'


def feature_frame(df, engineered=True):
    x = df[FINANCIAL].copy()
    if engineered:
        x['balance_limit_ratio'] = x.BILL_AMT1 / x.LIMIT_BAL
        x['mean_balance_limit_ratio'] = x[[f'BILL_AMT{i}' for i in range(1, 7)]].mean(axis=1) / x.LIMIT_BAL
        x['delayed_months'] = (x[PAY] > 0).sum(axis=1)
        x['balance_change_limit_ratio'] = (x.BILL_AMT1 - x.BILL_AMT6) / x.LIMIT_BAL
    return x


def partition(df):
    groups = pd.util.hash_pandas_object(df[FINANCIAL], index=False).astype(str)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    dev, test = next(splitter.split(df, df.default, groups))
    splitter = StratifiedGroupKFold(4, shuffle=True, random_state=SEED + 1)
    train_pos, val_pos = next(splitter.split(df.iloc[dev], df.default.iloc[dev], groups.iloc[dev]))
    result = pd.DataFrame({'ID': df.ID, 'group': groups, 'split': ''})
    result.loc[dev[train_pos], 'split'] = 'train'
    result.loc[dev[val_pos], 'split'] = 'validation'
    result.loc[test, 'split'] = 'test'
    assert result.groupby('group').split.nunique().max() == 1
    return result


def main():
    raw = ROOT / 'data/raw/default of credit card clients.xls'
    for folder in ['data/raw', 'data/processed', 'reports', 'models']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = [n for n in archive.namelist() if n.endswith('.xls')]
            assert len(names) == 1
            raw.write_bytes(archive.read(names[0]))
    df = pd.read_excel(raw, header=1)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'default payment next month': 'default'})
    validate(df)
    # Frequencies are captured BEFORE cleaning, so recoding is auditable.
    frequencies = pd.concat([df[c].value_counts().sort_index().rename_axis('value').reset_index(name='count').assign(column=c) for c in PAY + DEMOGRAPHICS[:3]])
    frequencies.to_csv(ROOT / 'reports/raw_category_counts.csv', index=False)
    df.describe().T.to_csv(ROOT / 'reports/raw_descriptives.csv')
    audit = {'source_url': URL, 'sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
             'rows': len(df), 'raw_predictors': 23, 'missing_cells': int(df.isna().sum().sum()),
             'default_count': int(df.default.sum()), 'default_rate': float(df.default.mean()),
             'duplicate_financial_profiles_beyond_first': int(df.duplicated(FINANCIAL).sum()),
             'negative_bill_cells': int((df[[f'BILL_AMT{i}' for i in range(1, 7)]] < 0).sum().sum()),
             'education_recoded': int(df.EDUCATION.isin([0, 5, 6]).sum()),
             'marriage_recoded': int((df.MARRIAGE == 0).sum())}
    df['EDUCATION'] = df.EDUCATION.replace({0: 4, 5: 4, 6: 4})
    df['MARRIAGE'] = df.MARRIAGE.replace({0: 3})
    assignments = partition(df)
    df.to_csv(ROOT / 'data/processed/clients.csv', index=False)
    assignments.to_csv(ROOT / 'data/processed/splits.csv', index=False)
    joined = df.merge(assignments, on='ID', validate='one_to_one')
    audit['conflicting_label_groups'] = int((joined.groupby('group').default.nunique() > 1).sum())
    summary = joined.groupby('split').default.agg(['size', 'sum', 'mean'])
    summary.to_csv(ROOT / 'reports/split_summary.csv')
    save_json(ROOT / 'reports/data_audit.json', audit)
    print(json.dumps(audit, indent=2))
    print(summary.to_string())


def load():
    df = pd.read_csv(ROOT / 'data/processed/clients.csv')
    splits = pd.read_csv(ROOT / 'data/processed/splits.csv', dtype={'group': str})
    return df.merge(splits, on='ID', validate='one_to_one')


if __name__ == '__main__':
    main()
