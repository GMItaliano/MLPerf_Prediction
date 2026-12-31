import os
import sys
import numpy as np
import pandas as pd

# Add parent directory to path so we can import logger_setup
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classifier import Classifier
from dataset.create_dataset import DatasetCreator, dataset_inp2out, DEFAULT_WINDOW_LONG, DEFAULT_WINDOW_SHORT
from dataset._data_transform import data_transform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from logger_setup import get_logger
logger = get_logger("run_classifier")

RATIO_TRAIN_TEST = 0.9
TRAIN_SEED = 7

def _create_dataset_dir():
    """Create dataset storage directory if it doesn't exist."""
    dataset_path = os.path.join(os.path.dirname(__file__), 'dataset', '_stored_data')
    os.makedirs(dataset_path, exist_ok=True)
    return dataset_path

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
    if "solo" in arr[:k]:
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
                if fname not in evs_cfg:
                    raise ValueError(f"No event list configured for benchmark {fname!r}")
                spec_evs = evs_cfg[fname]
                if not spec_evs:
                    raise ValueError(f"Event list for benchmark {fname!r} is empty")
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
    
    def _save_datasets(self, benchmark_name, scen_df, Xtr, ytr, Xte, yte, groups_tr, groups_te, meta):
        """Save training and test datasets to disk."""
        try:
            dataset_path = _create_dataset_dir()
            
            # Create benchmark subfolder
            bench_path = os.path.join(dataset_path, benchmark_name)
            os.makedirs(bench_path, exist_ok=True)
            
            # Save feature matrices as pickle (preserves numpy arrays)
            import pickle
            
            with open(os.path.join(bench_path, 'Xtr.pkl'), 'wb') as f:
                pickle.dump(Xtr, f)
            with open(os.path.join(bench_path, 'Xte.pkl'), 'wb') as f:
                pickle.dump(Xte, f)
            
            # Save targets as pickle
            with open(os.path.join(bench_path, 'ytr.pkl'), 'wb') as f:
                pickle.dump(ytr, f)
            with open(os.path.join(bench_path, 'yte.pkl'), 'wb') as f:
                pickle.dump(yte, f)
            
            # Save groups/metadata as pickle
            with open(os.path.join(bench_path, 'groups_tr.pkl'), 'wb') as f:
                pickle.dump(groups_tr, f)
            with open(os.path.join(bench_path, 'groups_te.pkl'), 'wb') as f:
                pickle.dump(groups_te, f)
            
            # Save full scenario dataframe as CSV
            scen_df.to_csv(os.path.join(bench_path, 'scenario_df.csv'), index=False)
            
            # Save metadata as pickle
            with open(os.path.join(bench_path, 'metadata.pkl'), 'wb') as f:
                pickle.dump(meta, f)
            
            # Save data summary
            summary = {
                'benchmark': benchmark_name,
                'Xtr_shape': Xtr.shape,
                'Xte_shape': Xte.shape,
                'ytr_shape': ytr.shape,
                'yte_shape': yte.shape,
                'train_scenarios': sorted(list(set(groups_tr))),
                'test_scenarios': sorted(list(set(groups_te))),
                'n_train_scenarios': len(set(groups_tr)),
                'n_test_scenarios': len(set(groups_te)),
                'features': Xtr.shape[1],
                'train_samples': Xtr.shape[0],
                'test_samples': Xte.shape[0],
            }
            
            import json
            with open(os.path.join(bench_path, 'data_summary.json'), 'w') as f:
                json.dump(summary, f, indent=2)
            
            logger.info(f"✓ Saved {benchmark_name} dataset to: {bench_path}")
            logger.info(f"  - Training: {summary['train_samples']} samples, {summary['features']} features")
            logger.info(f"  - Testing: {summary['test_samples']} samples, {summary['features']} features")
            logger.info(f"  - Train scenarios: {summary['n_train_scenarios']}, Test scenarios: {summary['n_test_scenarios']}")
            
            return bench_path
        except Exception as e:
            logger.error(f"Failed to save datasets for {benchmark_name}: {str(e)}", exc_info=True)
            return None

    def validate(self):
        tmp_data, tmp_cfg = self._load_data()
        scen_df = self._prepare_datasets(tmp_data, tmp_cfg)

        scenarios = scen_df['scenario'].unique().tolist()
        logger.info("Available scenarios: %s", scenarios)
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
            
            # Save the datasets for this benchmark
            self._save_datasets(name, scen_df, Xtr, ytr, Xte, yte, groups_tr, groups_te, meta)

            results_df, overall = self.models.training_evaluation(
                Xtr, ytr, Xte, yte, groups=(groups_tr, groups_te),
                #save_dir=self.classifier_config.get('plot_dir', 'plots'),
                group_name="scenario",
                training_rounds=int(self.classifier_config.get("training_rounds", 5))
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
                logger.info("Randomness summary:\n%s", rnd.groupby('model')[['MAE_overall','R2_overall']].mean())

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