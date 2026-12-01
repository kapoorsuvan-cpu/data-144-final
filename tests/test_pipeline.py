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


def test_cv_groups_disjoint():
    from sklearn.model_selection import StratifiedGroupKFold
    from src.data import SEED
    df = load().query("split == 'train'")
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=SEED+2).split(df, df.default, df.group):
        assert not set(df.group.iloc[a]) & set(df.group.iloc[b])
        assert set(df.default.iloc[b]) == {0, 1}


def test_saved_test_metrics_and_selection():
    import json
    from src.data import ROOT
    r = ROOT / 'reports'
    if not (r / 'test_predictions.csv').exists():
        import pytest
        pytest.skip('Final experiment not run yet')
    selection = json.loads((r / 'selection.json').read_text())
    cv = pd.read_csv(r / 'cv_results.csv')
    winner = cv.loc[cv.mean_test_ap.idxmax()]
    assert selection['selected_model'] == winner.model
    assert selection['test_used_for_selection'] is False
    predictions = pd.read_csv(r / 'test_predictions.csv')
    actual = metrics(predictions.actual, predictions.probability)
    scores = pd.read_csv(r / 'final_scores.csv')
    saved = scores.query("model == 'selected_refit' and split == 'test'").iloc[0]
    for key, value in actual.items():
        assert np.isclose(saved[key], value)
    assert not set(predictions.ID) & set(load().query("split != 'test'").ID)
    np.testing.assert_array_equal(top_mask(predictions.probability), predictions.review_top10)


def test_loss_objective_and_convergence():
    from src.data import ROOT
    loss = pd.read_csv(ROOT / 'reports/loss_convergence.csv')
    np.testing.assert_allclose(loss.train_log_loss + loss.l2_penalty, loss.regularized_train_objective)
    assert loss.regularized_train_objective.iloc[-1] < loss.regularized_train_objective.iloc[0]
    assert not loss.convergence_warning.iloc[-1]
