"""Inspect fitted models to make loss/impurity explanations concrete."""
import json
import joblib
import numpy as np
import pandas as pd
from src.data import ROOT, save_json


def main():
    rows = []
    for label, file in [('unrestricted_tree', 'baseline_tree'), ('tuned_tree', 'tuned_tree')]:
        model = joblib.load(ROOT / f'models/{file}.joblib')
        tree = model.named_steps['model'].tree_
        left, right = tree.children_left[0], tree.children_right[0]
        weighted_after = (tree.weighted_n_node_samples[left]*tree.impurity[left] + tree.weighted_n_node_samples[right]*tree.impurity[right]) / tree.weighted_n_node_samples[0]
        rows.append({'model': label, 'root_feature': model.named_steps['preprocess'].get_feature_names_out()[tree.feature[0]],
            'threshold': tree.threshold[0], 'root_gini': tree.impurity[0],
            'weighted_child_gini': weighted_after, 'gini_reduction': tree.impurity[0]-weighted_after,
            'depth': tree.max_depth, 'nodes': tree.node_count, 'leaves': model.named_steps['model'].get_n_leaves()})
    pd.DataFrame(rows).to_csv(ROOT / 'reports/tree_impurity_examples.csv', index=False)
    model = joblib.load(ROOT / 'models/final_model.joblib')
    save_json(ROOT / 'reports/final_model_parameters.json', model.named_steps['model'].get_params())
    examples = []
    for y, p in [(1, .9), (1, .6), (1, .1), (0, .9), (0, .1)]:
        examples.append({'illustrative_y': y, 'illustrative_p': p, 'individual_log_loss': -(y*np.log(p)+(1-y)*np.log(1-p))})
    pd.DataFrame(examples).to_csv(ROOT / 'reports/illustrative_log_loss.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
