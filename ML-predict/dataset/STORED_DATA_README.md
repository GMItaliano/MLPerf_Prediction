# Stored prediction datasets

Running `python run_classifier.py` from `ML-predict/` saves a dataset under `dataset/_stored_data/<benchmark>/` for each benchmark or pooled run.

Each directory contains training and test feature arrays (`Xtr.pkl`, `Xte.pkl`), target arrays (`ytr.pkl`, `yte.pkl`), scenario groups (`groups_tr.pkl`, `groups_te.pkl`), split metadata (`metadata.pkl`), a scenario dataframe (`scenario_df.csv`), and a summary (`data_summary.json`). Existing files for the same benchmark are overwritten on a later run.

From the `ML-predict/` directory, load a dataset with:

```python
from dataset._load_stored_data import load_stored_dataset

Xtr, ytr, Xte, yte, groups_tr, groups_te, scenario_df, metadata, summary = (
    load_stored_dataset("clean_basicmath_small")
)
```

Only load pickle files from a trusted source. Unpickling untrusted data can execute code. The bundled examples contain synthetic traces and are for demonstrating the workflow.
