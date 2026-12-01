"""Leakage-safe pipelines and probability/ranking metrics."""
import math
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, log_loss, brier_score_loss, confusion_matrix)
from src.data import PAY, MONEY, SEED


def make_model(kind, engineered=True, **params):
    numeric = MONEY + (['balance_limit_ratio', 'mean_balance_limit_ratio',
                        'delayed_months', 'balance_change_limit_ratio'] if engineered else [])
    preprocess = ColumnTransformer([
        ('numeric', StandardScaler() if kind == 'logistic' else 'passthrough', numeric),
        ('status', OneHotEncoder(handle_unknown='ignore', sparse_output=False), PAY),
    ], remainder='drop')
    models = {
        'dummy': lambda: DummyClassifier(strategy='prior'),
        'logistic': lambda: LogisticRegression(C=1.0, solver='lbfgs', max_iter=1500, tol=1e-6, random_state=SEED),
        'tree': lambda: DecisionTreeClassifier(random_state=SEED),
        'forest': lambda: RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=SEED),
    }
    model = models[kind]()
    model.set_params(**params)
    return Pipeline([('preprocess', preprocess), ('model', model)])


def top_mask(probability, fraction=0.10):
    p = np.asarray(probability)
    if not 0 < fraction <= 1 or len(p) == 0:
        raise ValueError('Nonempty probabilities and fraction in (0, 1] required')
    k = math.ceil(fraction * len(p))
    chosen = np.zeros(len(p), dtype=bool)
    chosen[np.argsort(-p, kind='stable')[:k]] = True
    return chosen


def metrics(y, probability, threshold=0.5):
    y, p = np.asarray(y), np.asarray(probability)
    pred = p >= threshold
    top = top_mask(p)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision10 = float(y[top].mean())
    return {'n': len(y), 'default_rate': float(y.mean()),
            'accuracy': accuracy_score(y, pred), 'average_precision': average_precision_score(y, p),
            'roc_auc': roc_auc_score(y, p), 'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0), 'f1': f1_score(y, pred, zero_division=0),
            'log_loss': log_loss(y, p, labels=[0, 1]), 'brier': brier_score_loss(y, p),
            'precision_at_10pct': precision10, 'recall_at_10pct': float(y[top].sum() / y.sum()),
            'lift_at_10pct': precision10 / y.mean(), 'reviewed': int(top.sum()),
            'defaults_captured': int(y[top].sum()), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
