import os
import numpy as np
import pandas as pd

from classifier import Classifier
from dataset.create_dataset import DatasetCreator, dataset_inp2out, DEFAULT_WINDOW_LONG, DEFAULT_WINDOW_SHORT
from dataset._data_transform import data_transform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from logger_setup import setup_logger
logger = setup_logger("run_classifier", log_file="run_classifier.log")

RATIO_TRAIN_TEST = 0.9
TRAIN_SEED = 7

def _classifier_config(file: str) -> dict:
    try:
        import yaml
        curr_path = os.path.dirname(os.path.abspath(__file__))
        file = os.path.join(curr_path, file)
        with open(file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.info(f"Error loading configuration file: {e}")
        raise


def _random_split(scenarios, ratio=RATIO_TRAIN_TEST, seed=TRAIN_SEED):
    rng = np.random.default_rng(seed)
    arr = np.array(scenarios)
    rng.shuffle(arr)
    k = int(len(arr) * ratio)

    # mantain solo in the test set if present
    if "solo" in arr[k:]:
        arr = np.array([s for s in arr if s != "solo"])
        rng.shuffle(arr)
        k = int(len(arr) * ratio)
        arr = np.append(arr, "solo")
    return arr[:k].tolist(), arr[k:].tolist()

class Run_Classifier:
    def __init__(self, models='all', dataset_config=None, classifier_config=None):
        self.models = Classifier(models, classifier_config)
        self.dataset_config = dataset_config or {}
        self.classifier_config = classifier_config or {}

    def _load_data(self):
        tmp_data, tmp_cfg = {}, {}
        for path in self.dataset_config.get('input_dirs', []):
            fname = os.path.basename(path)
            evs_cfg = self.dataset_config.get("use_ExtractAI_events", None)
            if isinstance(evs_cfg, dict):
                spec_evs = evs_cfg.get(fname, {})
            else:
                spec_evs = None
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
        logger.info("Available scenarios:", scenarios)
        tr_scen, te_scen = _random_split(scenarios, ratio=RATIO_TRAIN_TEST, seed=TRAIN_SEED)

        if self.classifier_config.get('dataset_type', 'bench') == 'bench':
            bench_groups = scen_df.groupby("bench")
        else:
            bench_groups = [("all_data", scen_df)]

        for name, data in bench_groups:

            logger.info(f"\n=== Benchmark: {name} ===")

            Xtr, ytr, Xte, yte, meta = dataset_inp2out(
                data, target_col="y_target",
                train_scenarios=tr_scen, test_scenarios=te_scen
            )
            groups_tr = meta["train_groups"]["scenario"]
            groups_te = meta["test_groups"]["scenario"]

            results_df, overall = self.models.training_evaluation(
                Xtr, ytr, Xte, yte, groups=(groups_tr, groups_te),
                #save_dir=self.classifier_config.get('plot_dir', 'plots'),
                group_name="scenario"
            )
            logger.info("\n=== Overall (held-out) ===")
            logger.info(pd.DataFrame(overall).T)

            if self.classifier_config.get('randomness_repeats', 0) > 0:
                rnd = self.models.evaluate_scenario_randomness(
                    data,
                    n_repeats=int(self.classifier_config['randomness_repeats']),
                    group_name="scenario",
                    #save_dir=self.classifier_config.get('plot_dir', 'plots')
                )
                logger.info("\nRandomness summary:\n", rnd.groupby('model')[['MAE_overall','R2_overall']].mean())

    def train(self, X_train, y_train, train_rounds=5):
        rounds = self.classifier_config.get('training_rounds', train_rounds)
        for _ in range(rounds):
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