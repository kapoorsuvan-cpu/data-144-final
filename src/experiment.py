"""Stage-separated experiments: test is only scored by the final command."""
import argparse
import json
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss, fbeta_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from src.data import ROOT, SEED, load, feature_frame, save_json
from src.modeling import make_model, metrics, top_mask

REPORTS = ROOT / 'reports'


def data_parts():
    df = load()
    return {s: df.loc[df.split == s].copy() for s in ['train', 'validation', 'test']}


def fit_logged(model, x, y):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    return {'seconds': time.perf_counter()-start,
            'warnings': [str(w.message) for w in caught],
            'iterations': getattr(model.named_steps['model'], 'n_iter_', np.array([])).tolist()}


def score(model, frame):
    return metrics(frame.default, model.predict_proba(feature_frame(frame))[:, 1])


def baseline():
    parts = data_parts()
    train = parts['train']
    x, y = feature_frame(train), train.default
    rows, fit_log = [], {}
    for kind in ['dummy', 'logistic', 'tree', 'forest']:
        model = make_model(kind)
        fit_log[kind] = fit_logged(model, x, y)
        joblib.dump(model, ROOT / f'models/baseline_{kind}.joblib')
        for split in ['train', 'validation']:
            row = {'model': kind, 'split': split, **score(model, parts[split])}
            rows.append(row)
            print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / 'baseline_scores.csv', index=False)
    save_json(REPORTS / 'baseline_fit_log.json', fit_log)
    # Fresh fits at each cap: these are budgets, not callbacks from one run.
    convergence = []
    for cap in [1, 2, 5, 10, 25, 50, 100, 300, 1500]:
        model = make_model('logistic', max_iter=cap)
        info = fit_logged(model, x, y)
        train_loss = log_loss(y, model.predict_proba(x)[:, 1])
        penalty = np.square(model.named_steps['model'].coef_).sum() / (2 * len(y))
        convergence.append({'iteration_budget': cap, 'actual_iterations': info['iterations'][0],
            'train_log_loss': train_loss, 'l2_penalty': penalty,
            'regularized_train_objective': train_loss + penalty,
            'validation_log_loss': log_loss(parts['validation'].default, model.predict_proba(feature_frame(parts['validation']))[:, 1]),
            'convergence_warning': any('converge' in w.lower() or 'limit' in w.lower() for w in info['warnings'])})
    pd.DataFrame(convergence).to_csv(REPORTS / 'loss_convergence.csv', index=False)


def tune():
    parts = data_parts()
    train, val = parts['train'], parts['validation']
    x, y = feature_frame(train), train.default
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED+2).split(x, y, train.group))
    for a, b in cv:
        assert not set(train.group.iloc[a]) & set(train.group.iloc[b])
    # Exhaustive small grids, determined after baseline inspection and logged before execution.
    grids = {
        'logistic': {'model__C': [0.01, 0.1, 1, 10]},
        'tree': {'model__max_depth': [3, 6, 12], 'model__min_samples_leaf': [10, 50]},
        'forest': {'model__max_depth': [8, 16, None], 'model__min_samples_leaf': [5, 20], 'model__max_features': ['sqrt', 0.5]},
    }
    all_cv, summaries, leaders, fit_logs = [], [], {}, {}
    for kind, grid in grids.items():
        search = GridSearchCV(make_model(kind), grid, scoring={'ap': 'average_precision', 'log_loss': 'neg_log_loss', 'auc': 'roc_auc'},
                              refit='ap', cv=cv, return_train_score=True, n_jobs=2, error_score='raise')
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            search.fit(x, y)
        fit_logs[kind] = {'seconds': time.perf_counter()-start, 'warnings': [str(w.message) for w in caught]}
        results = pd.DataFrame(search.cv_results_)
        results['model'] = kind
        results['params'] = results.params.map(lambda p: json.dumps(p, sort_keys=True))
        all_cv.append(results)
        leaders[kind] = {'params': {k.replace('model__', ''): v for k, v in search.best_params_.items()},
                         'cv_ap': float(search.best_score_)}
        joblib.dump(search.best_estimator_, ROOT / f'models/tuned_{kind}.joblib')
        for split in ['train', 'validation']:
            summaries.append({'model': kind, 'split': split, **score(search.best_estimator_, parts[split])})
        print(kind, leaders[kind], flush=True)
    pd.concat(all_cv, ignore_index=True).to_csv(REPORTS / 'cv_results.csv', index=False)
    pd.DataFrame(summaries).to_csv(REPORTS / 'tuned_scores.csv', index=False)
    save_json(REPORTS / 'tuning_fit_log.json', fit_logs)
    kind = max(leaders, key=lambda k: leaders[k]['cv_ap'])
    chosen = joblib.load(ROOT / f'models/tuned_{kind}.joblib')
    p = chosen.predict_proba(feature_frame(val))[:, 1]
    thresholds = np.linspace(.05, .8, 151)
    threshold_rows = [{'threshold': float(t), 'f2': fbeta_score(val.default, p >= t, beta=2),
                       **metrics(val.default, p, t)} for t in thresholds]
    pd.DataFrame(threshold_rows).to_csv(REPORTS / 'validation_thresholds.csv', index=False)
    # Deterministic tie-break: smaller threshold wins equal F2 values.
    threshold = float(max(threshold_rows, key=lambda r: r['f2'])['threshold'])
    # Diagnostic ablation; kept out of selection to preserve the declared CV rule.
    raw_model = make_model(kind, engineered=False, **leaders[kind]['params'])
    raw_model.fit(feature_frame(train, False), y)
    raw_scores = metrics(val.default, raw_model.predict_proba(feature_frame(val, False))[:, 1])
    pd.DataFrame([{'features': 'raw_financial', **raw_scores}, {'features': 'financial_plus_engineered', **metrics(val.default, p)}]).to_csv(REPORTS / 'feature_ablation.csv', index=False)
    importance = permutation_importance(chosen, feature_frame(val), val.default,
        scoring='average_precision', n_repeats=5, random_state=SEED, n_jobs=2)
    pd.DataFrame({'feature': feature_frame(val).columns, 'ap_drop_mean': importance.importances_mean,
                  'ap_drop_std': importance.importances_std}).sort_values('ap_drop_mean', ascending=False).to_csv(REPORTS / 'validation_importance.csv', index=False)
    save_json(REPORTS / 'selection.json', {'selected_model': kind, 'params': leaders[kind]['params'],
        'all_family_winners': leaders, 'rule': 'maximum mean 3-fold training CV average precision',
        'engineered_features': True, 'threshold_f2': threshold, 'review_fraction': .1,
        'frozen_utc': datetime.now(timezone.utc).isoformat(), 'test_used_for_selection': False})
    print('FROZEN SELECTION', kind, 'validation F2 threshold', threshold, flush=True)


def final():
    selection = json.loads((REPORTS / 'selection.json').read_text())
    parts = data_parts()
    dev = pd.concat([parts['train'], parts['validation']])
    test = parts['test']
    model = make_model(selection['selected_model'], **selection['params'])
    fit_info = fit_logged(model, feature_frame(dev), dev.default)
    joblib.dump(model, ROOT / 'models/final_model.joblib')
    rows = []
    for name, frame in [('development_refit', dev), ('test', test)]:
        rows.append({'model': 'selected_refit', 'split': name, **score(model, frame)})
    # Retrospective baseline comparisons; selection.json is already frozen.
    for kind in ['dummy', 'logistic', 'tree', 'forest']:
        baseline_model = joblib.load(ROOT / f'models/baseline_{kind}.joblib')
        rows.append({'model': f'baseline_{kind}', 'split': 'test', **score(baseline_model, test)})
    pd.DataFrame(rows).to_csv(REPORTS / 'final_scores.csv', index=False)
    p = model.predict_proba(feature_frame(test))[:, 1]
    reviewed = top_mask(p)
    pd.DataFrame({'ID': test.ID, 'group': test.group, 'actual': test.default,
                  'probability': p, 'review_top10': reviewed}).to_csv(REPORTS / 'test_predictions.csv', index=False)
    policies = [{'policy': 'threshold_0.5', **metrics(test.default, p)},
                {'policy': 'validation_f2_threshold', **metrics(test.default, p, selection['threshold_f2'])}]
    pd.DataFrame(policies).to_csv(REPORTS / 'threshold_test_scores.csv', index=False)
    subgroups = []
    audit = test.assign(probability=p, reviewed=reviewed)
    audit['age_band'] = pd.cut(audit.AGE, bins=[0, 30, 45, 65, np.inf], labels=['<=30', '31-45', '46-65', '>65']).astype(str)
    for column in ['SEX', 'age_band']:
        for group, frame in audit.groupby(column):
            hits = int((frame.default * frame.reviewed).sum())
            subgroups.append({'attribute': column, 'group': group, 'n': len(frame),
                'defaults': int(frame.default.sum()), 'default_rate': frame.default.mean(),
                'selection_rate': frame.reviewed.mean(), 'selected': int(frame.reviewed.sum()),
                'precision_selected': hits/frame.reviewed.sum() if frame.reviewed.sum() else None,
                'recall_selected': hits/frame.default.sum() if frame.default.sum() else None})
    pd.DataFrame(subgroups).to_csv(REPORTS / 'subgroup_audit.csv', index=False)
    # Cluster bootstrap accounts for repeated financial profiles; conditional on fitted model.
    rng = np.random.default_rng(SEED)
    indices = list(audit.groupby('group', sort=False).indices.values())
    draws = []
    for _ in range(400):
        sample = np.concatenate([indices[i] for i in rng.integers(0, len(indices), len(indices))])
        m = metrics(audit.default.iloc[sample], p[sample])
        draws.append({k: m[k] for k in ['average_precision', 'roc_auc', 'log_loss', 'precision_at_10pct', 'recall_at_10pct']})
    pd.DataFrame(draws).quantile([.025, .975]).to_csv(REPORTS / 'test_cluster_bootstrap_ci.csv')
    save_json(REPORTS / 'run_manifest.json', {'seed': SEED, 'python': platform.python_version(),
        'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
        'execution_utc': datetime.now(timezone.utc).isoformat(),
        'selection': selection, 'fit': fit_info,
        'source_commit_before_final': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'data_sha256': json.loads((REPORTS/'data_audit.json').read_text())['sha256']})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['baseline', 'tune', 'final'])
    args = parser.parse_args()
    {'baseline': baseline, 'tune': tune, 'final': final}[args.stage]()
