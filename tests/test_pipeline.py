import numpy as np
import pandas as pd
from src.data import load, feature_frame, FINANCIAL
from src.modeling import top_mask, metrics, make_model


def test_partition_integrity():
    df = load()
    assert len(df) == 30000 and df.ID.is_unique
    assert set(df.split) == {'train', 'validation', 'test'}
    assert df.groupby('group').split.nunique().max() == 1
    assert df.groupby(FINANCIAL, dropna=False).split.nunique().max() == 1


def test_features_have_no_target_id_or_demographics():
    df = load().head(20)
    features = feature_frame(df)
    changed = df.assign(default=1-df.default, ID=-1, SEX=999, AGE=999)
    pd.testing.assert_frame_equal(features, feature_frame(changed))
    assert len(features.columns) == 23
    np.testing.assert_allclose(features.balance_limit_ratio, df.BILL_AMT1 / df.LIMIT_BAL)


def test_top_budget_and_ties():
    np.testing.assert_array_equal(top_mask([.5, .5, .5], .34), [True, True, False])
    m = metrics([1, 0, 1, 0], [.9, .8, .2, .1])
    assert m['defaults_captured'] == 1 and m['reviewed'] == 1
    assert m['precision_at_10pct'] == 1 and m['recall_at_10pct'] == .5
    assert m['tp'] == m['fp'] == m['fn'] == m['tn'] == 1


def test_scaler_train_only_and_unseen_category():
    df = load().head(100)
    x = feature_frame(df)
    pipe = make_model('logistic').fit(x, df.default)
    scaler = pipe.named_steps['preprocess'].named_transformers_['numeric']
    assert scaler.mean_[0] == x.LIMIT_BAL.mean()
    original = scaler.mean_.copy()
    unseen = x.iloc[:2].copy()
    unseen['PAY_0'] = 999
    unseen['LIMIT_BAL'] = 1e10
    assert pipe.predict_proba(unseen).shape == (2, 2)
    np.testing.assert_array_equal(original, scaler.mean_)
