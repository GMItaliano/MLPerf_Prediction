# ML performance prediction

This repository contains research prototypes developed for an MSc thesis project. They estimate slowdown from scenario-level PMU traces and explore event time-series prediction. The results depend on the available workloads, interference scenarios and validation splits.

## Quick start

Python 3.12 or newer is required; Python 3.14 was used for the current smoke test. From the repository root, create a virtual environment and install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements file specifies minimum versions rather than a locked environment, so installed versions may vary. To run the prediction example:

```sh
cd ML-predict
python run_classifier.py
```

The default configuration uses synthetic sample traces under `examples/`. The configured scenario labels are demonstration inputs. The results are not measurements and do not reproduce the dissertation's Figure 25.

To run the exploratory forecasting example:

```sh
cd ../ML-forecast
python run_forecast.py
```

Both commands use paths relative to their respective directories. Replace `dataset.input_dirs` in each `config.yaml` to use your own traces. Each benchmark directory needs `solo.csv` and scenario CSVs with corresponding numeric event columns. In ML-predict, map benchmark directory names to event lists and supply measured `expected_performance` ratios for each scenario. The target is scenario execution time divided by the workload's solo execution time.

To run the tests from the repository root, with the virtual environment active:

```sh
python -m unittest discover -s tests -p 'test_predict_release.py'
python -m unittest discover -s tests -p 'test_forecast_isolation.py'
```

Scenario splits do not establish generalization to unseen workloads. A complete assessment needs independent hardware runs, training-only event selection, common test splits and suitable baselines. The current forecasting script runs an exploratory, hard-coded benchmark and event. The [stored dataset guide](ML-predict/dataset/STORED_DATA_README.md) describes the output files. Pickle files generated or loaded by the dataset utilities must only be loaded from trusted sources.

## License

This project is available under the [MIT License](LICENSE).
