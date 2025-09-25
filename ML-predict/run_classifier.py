import os
import numpy as np
import pandas as pd

from classifier import Classifier
from dataset.create_dataset import DatasetCreator, dataset_inp2out, DEFAULT_WINDOW_LONG, DEFAULT_WINDOW_SHORT
from dataset._data_transform import data_transform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _classifier_config(file: str) -> dict:
    try:
        import yaml
        curr_path = os.path.dirname(os.path.abspath(__file__))
        file = os.path.join(curr_path, file)
        with open(file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading configuration file: {e}")
        raise


def _random_split(scenarios, ratio=0.7, seed=7):
    rng = np.random.default_rng(seed)
    arr = np.array(scenarios)
    rng.shuffle(arr)
    k = int(len(arr) * ratio)
    return arr[:k].tolist(), arr[k:].tolist()

class Run_Classifier:
    def __init__(self, models='all', dataset_config=None, classifier_config=None):
        self.models = Classifier(models)
        self.dataset_config = dataset_config or {}
        self.classifier_config = classifier_config or {}

    def _load_data(self):
        tmp_data, tmp_cfg = {}, {}
        for path in self.dataset_config.get('input_dirs', []):
            fname = os.path.basename(path)
            if self.dataset_config.get("use_ExtractAI_events", False):
                spec_evs = self.dataset_config.get("use_ExtractAI_events", {}).get(fname, {})
            data, data_cfg = data_transform(path, specific_events=spec_evs)
            tmp_data[fname] = data
            tmp_cfg[fname]  = data_cfg
        return tmp_data, tmp_cfg

    def _prepare_datasets(self, tmp_data, tmp_cfg):
        ds = DatasetCreator(
            tmp_data, tmp_cfg,
            self.dataset_config.get('expected_performance', {}),
            target=self.dataset_config.get('target', 'absolute'),
            w_short=self.dataset_config.get('window_short', DEFAULT_WINDOW_SHORT),
            w_long=self.dataset_config.get('window_long', DEFAULT_WINDOW_LONG),
            training=self.dataset_config.get('training', True)
        )
        # returns scenario-level dataset as in your current code
        return ds.overall_scenario_level_dataset()

    def validate(self):
        tmp_data, tmp_cfg = self._load_data()
        scen_df = self._prepare_datasets(tmp_data, tmp_cfg)

        scenarios = scen_df['scenario'].unique().tolist()
        print("Available scenarios:", scenarios)
        tr_scen, te_scen = _random_split(scenarios, ratio=0.7, seed=7)

        Xtr, ytr, Xte, yte, meta = dataset_inp2out(
            scen_df, target_col="y_target",
            train_scenarios=tr_scen, test_scenarios=te_scen
        )
        groups_tr = meta["train_groups"]["scenario"]
        groups_te = meta["test_groups"]["scenario"]

        results_df, overall = self.models.training_evaluation(
            Xtr, ytr, Xte, yte, groups=(groups_tr, groups_te),
            #save_dir=self.classifier_config.get('plot_dir', 'plots'),
            group_name="scenario"
        )
        print("\n=== Overall (held-out) ===")
        print(pd.DataFrame(overall).T)

        if self.classifier_config.get('randomness_repeats', 0) > 0:
            rnd = self.models.evaluate_scenario_randomness(
                scen_df,
                n_repeats=int(self.classifier_config['randomness_repeats']),
                group_name="scenario",
                #save_dir=self.classifier_config.get('plot_dir', 'plots')
            )
            print("\nRandomness summary:\n", rnd.groupby('model')[['MAE_overall','R2_overall']].mean())

    def train(self, X_train, y_train, train_rounds=5):
        for _ in range(train_rounds if self.classifier_config.get('training_rounds') is None else self.classifier_config.get('training_rounds')):
            self.models.fit(X_train, y_train)

    def predict(self, X_test):
        return self.models.predict(X_test)
    
    def run(self):
        self.validate()


if __name__ == "__main__":
    config = _classifier_config('config.yaml')
    dataset_config = config.get('dataset', {})
    classifier_config = config.get('classifier', {})
    
    runner = Run_Classifier(models=classifier_config.get('models', 'all'),
                            dataset_config=dataset_config,
                            classifier_config=classifier_config)
    runner.run()