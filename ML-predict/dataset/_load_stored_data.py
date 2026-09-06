"""
Utility to load stored model training datasets.

Usage:
    from dataset._load_stored_data import load_stored_dataset
    
    Xtr, ytr, Xte, yte, groups_tr, groups_te, summary = load_stored_dataset('clean_basicmath_small')
"""

import os
import pickle
import json
import pandas as pd
import numpy as np
from pathlib import Path


def get_stored_data_dir():
    """Get path to stored data directory."""
    return os.path.join(os.path.dirname(__file__), '_stored_data')


def list_stored_benchmarks():
    """List all stored benchmark datasets."""
    data_dir = get_stored_data_dir()
    if not os.path.exists(data_dir):
        return []
    
    benchmarks = [d for d in os.listdir(data_dir) 
                  if os.path.isdir(os.path.join(data_dir, d))]
    return sorted(benchmarks)


def load_stored_dataset(benchmark_name):
    """
    Load a stored dataset by benchmark name.
    
    Parameters
    ----------
    benchmark_name : str
        Name of the benchmark (e.g., 'clean_basicmath_small')
    
    Returns
    -------
    tuple
        (Xtr, ytr, Xte, yte, groups_tr, groups_te, scenario_df, metadata, summary)
        - Xtr: Training features (numpy array)
        - ytr: Training targets (numpy array)
        - Xte: Test features (numpy array)
        - yte: Test targets (numpy array)
        - groups_tr: Training scenario groups (numpy array)
        - groups_te: Test scenario groups (numpy array)
        - scenario_df: Full scenario dataframe (pandas DataFrame)
        - metadata: Full metadata dict (dict)
        - summary: Data summary (dict with shapes and info)
    """
    data_dir = get_stored_data_dir()
    bench_path = os.path.join(data_dir, benchmark_name)
    
    if not os.path.exists(bench_path):
        raise FileNotFoundError(f"Benchmark '{benchmark_name}' not found in {data_dir}")
    
    # Load pickle files
    with open(os.path.join(bench_path, 'Xtr.pkl'), 'rb') as f:
        Xtr = pickle.load(f)
    with open(os.path.join(bench_path, 'Xte.pkl'), 'rb') as f:
        Xte = pickle.load(f)
    with open(os.path.join(bench_path, 'ytr.pkl'), 'rb') as f:
        ytr = pickle.load(f)
    with open(os.path.join(bench_path, 'yte.pkl'), 'rb') as f:
        yte = pickle.load(f)
    with open(os.path.join(bench_path, 'groups_tr.pkl'), 'rb') as f:
        groups_tr = pickle.load(f)
    with open(os.path.join(bench_path, 'groups_te.pkl'), 'rb') as f:
        groups_te = pickle.load(f)
    with open(os.path.join(bench_path, 'metadata.pkl'), 'rb') as f:
        metadata = pickle.load(f)
    
    # Load CSV and JSON
    scenario_df = pd.read_csv(os.path.join(bench_path, 'scenario_df.csv'))
    
    with open(os.path.join(bench_path, 'data_summary.json'), 'r') as f:
        summary = json.load(f)
    
    return Xtr, ytr, Xte, yte, groups_tr, groups_te, scenario_df, metadata, summary


def load_dataset_features_only(benchmark_name):
    """
    Load only the feature and target arrays (lightweight).
    
    Returns
    -------
    dict
        {'Xtr': ..., 'ytr': ..., 'Xte': ..., 'yte': ...}
    """
    Xtr, ytr, Xte, yte, _, _, _, _, _ = load_stored_dataset(benchmark_name)
    return {'Xtr': Xtr, 'ytr': ytr, 'Xte': Xte, 'yte': yte}


def print_dataset_info(benchmark_name):
    """Print information about a stored dataset."""
    try:
        _, _, _, _, _, _, scenario_df, _, summary = load_stored_dataset(benchmark_name)
        
        print(f"\n{'='*60}")
        print(f"Dataset: {summary['benchmark']}")
        print(f"{'='*60}")
        print(f"Training samples: {summary['train_samples']}")
        print(f"Test samples: {summary['test_samples']}")
        print(f"Total features: {summary['features']}")
        print(f"Training scenarios: {summary['n_train_scenarios']}")
        print(f"  {summary['train_scenarios']}")
        print(f"Test scenarios: {summary['n_test_scenarios']}")
        print(f"  {summary['test_scenarios']}")
        print(f"\nScenario DataFrame shape: {scenario_df.shape}")
        print(f"Columns: {list(scenario_df.columns)}")
        print(f"{'='*60}\n")
    except Exception as e:
        print(f"Error loading dataset info: {e}")


if __name__ == "__main__":
    # Example usage
    print("Available benchmarks:")
    for bench in list_stored_benchmarks():
        print(f"  - {bench}")
        print_dataset_info(bench)
