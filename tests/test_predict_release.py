import sys
import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch
from sklearn.dummy import DummyRegressor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ML-predict"))
from run_classifier import _random_split, Run_Classifier
from classifier import Classifier
from dataset.create_dataset import dataset_inp2out
from dataset._data_transform import only_specific_events


class PredictionSplit(unittest.TestCase):
    def test_all_missing_training_columns_are_excluded(self):
        frame = pd.DataFrame({
            "bench": ["a", "a", "a"],
            "scenario": ["train", "train", "test"],
            "y_target": [1.0, 1.1, 1.2],
            "common": [1.0, 2.0, 3.0],
            "test_only": [float("nan"), float("nan"), 42.0],
        })
        x_train, _, x_test, _, meta = dataset_inp2out(
            frame, "y_target", train_scenarios=["train"], test_scenarios=["test"]
        )
        self.assertEqual(meta["feature_cols"], ["common"])
        self.assertEqual(x_train.shape[1], 1)
        self.assertEqual(x_test.shape[1], 1)

    def test_no_matching_configured_events_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No configured events"):
            only_specific_events({"solo": pd.DataFrame({"present": [1.]})}, ["missing"])

    def test_partially_missing_events_are_reported(self):
        with self.assertLogs(level="WARNING") as logs:
            selected = only_specific_events({"solo": pd.DataFrame({"present": [1.]})}, ["present", "missing"])
        self.assertEqual(list(selected["solo"].columns), ["present"])
        self.assertIn("missing", logs.output[0])

    def test_missing_event_mapping_is_rejected(self):
        runner = Run_Classifier(
            models="GBR",
            dataset_config={"input_dirs": ["/data/unknown"], "use_ExtractAI_events": {"known": ["event"]}},
        )
        with self.assertRaisesRegex(ValueError, "No event list configured"):
            runner._load_data()

    def test_models_share_the_same_randomized_test_scenarios(self):
        scenarios = ["solo", "interf", "cc1", "cc2", "cc3", "cc4"]
        frame = pd.DataFrame({
            "bench": ["a"] * len(scenarios),
            "scenario": scenarios,
            "signal": [1., 2., 3., 4., 5., 6.],
            "y_target": [1., 1.1, 1.2, 1.3, 1.4, 1.5],
        })
        evaluator = Classifier("GBR", {"models": "all", "random_seed": 12})
        models = {"first": DummyRegressor(), "second": DummyRegressor()}
        with patch("classifier._all_models", return_value=models), patch("classifier.plot_predictions_two_panel"):
            result = evaluator.evaluate_scenario_randomness(frame, n_repeats=3)
        for repeat in range(1, 4):
            rows = result[result["repeat"] == repeat]
            first = set(rows.loc[rows["model"] == "first", "scenario"])
            second = set(rows.loc[rows["model"] == "second", "scenario"])
            self.assertTrue(first)
            self.assertEqual(first, second)

    def test_overall_metrics_use_the_full_test_set(self):
        evaluator = Classifier("GBR", {"models": "all"})
        model = DummyRegressor(strategy="mean")
        with patch("classifier._all_models", return_value={"dummy": model}), \
             patch("classifier.plot_training_progress_individual_runs"), \
             patch("classifier.plot_training_progress_with_statistics"), \
             patch("classifier.plot_predictions_two_panel"), \
             patch("classifier.plot_predictions_by_scenario"), \
             patch.object(evaluator, "evaluate_learning_curve"):
            _, scores = evaluator.training_evaluation(
                np.array([[0.], [1.]]), np.array([0., 0.]),
                np.array([[2.], [3.]]), np.array([0., 2.]),
                training_rounds=1,
                groups=(["train", "train"], ["test-a", "test-b"]),
            )
        self.assertAlmostEqual(scores["dummy"]["MAE_mean"], 1.0)

    def test_solo_is_held_out_for_multiple_seeds(self):
        for seed in range(20):
            train, test = _random_split(["solo", "interf", "cc1", "cc2"], ratio=0.75, seed=seed)
            self.assertNotIn("solo", train)
            self.assertIn("solo", test)
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(train + test), {"solo", "interf", "cc1", "cc2"})


if __name__ == "__main__":
    unittest.main()
