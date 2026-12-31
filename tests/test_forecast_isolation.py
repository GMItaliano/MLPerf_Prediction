import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ML-forecast"))
from forecastTrainer import _training_data


class ForecastIsolation(unittest.TestCase):
    def test_held_out_values_do_not_change_training_features(self):
        frame = pd.DataFrame({
            "scenario": ["train"] * 10 + ["test"] * 10,
            "solo_ev": list(range(10, 110, 10)) + list(range(1, 11)),
            "cc_solo": [4] * 10 + [3] * 10,
            "cc_interf": [4] * 10 + [5] * 10,
            "expected_ev_data": range(20),
        })
        changed = frame.copy()
        changed.loc[changed.scenario == "test", "solo_ev"] *= 10000
        _, original, _, _, _ = _training_data(frame, {"train"}, {"test"})
        _, updated, _, _, _ = _training_data(changed, {"train"}, {"test"})
        np.testing.assert_array_equal(original, updated)

    def test_overlapping_scenarios_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            _training_data(pd.DataFrame(), {"same"}, {"same"})


if __name__ == "__main__":
    unittest.main()
