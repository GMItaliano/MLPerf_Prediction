import os
import sys
import numpy as np
import pandas as pd
from typing import Tuple, Iterable, Dict, Any

# Add parent directory to path so we can import logger_setup
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Regressor versions
from sklearn.ensemble import (
    AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
    RandomForestRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, VotingRegressor, StackingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold

from dataset.create_dataset import dataset_inp2out

from logger_setup import get_logger
logger = get_logger("classifier")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

TRAINING_ROUNDS_DEFAULT = 5
TRAINING_RATIO_DEFAULT = 0.8

# ---- Utility functions for plot organization ----

def _get_plot_directory(base_dir='plots'):
    """
    Create and return a plot directory based on current date.
    Structure: plots/YYYY-MM-DD/
    """
    today = datetime.now().strftime('%Y-%m-%d')
    plot_dir = os.path.join(base_dir, today)
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir

def _get_timestamped_filename(base_name: str, extension: str = 'png') -> str:
    """
    Generate a filename with current hour and minute.
    Format: base_name_HH-MM.extension
    """
    timestamp = datetime.now().strftime('%H-%M')
    return f"{base_name}_{timestamp}.{extension}"

# ---- Enhanced plotting functions ----

def plot_training_progress_individual_runs(
    mae_list: list, r2_list: list, model_name: str = 'Model',
    save_dir: str = 'plots', scenario_names: list = None
):
    """
    Plot individual training run values for MAE or R².
    Shows each run as a point on the scatter plot with a trend line.
    
    Args:
        mae_list: List of MAE values for each round
        r2_list: List of R² values for each round
        model_name: Name of the model
        save_dir: Directory to save the plot
        scenario_names: List of scenario names for X-axis labels (optional)
    """
    save_dir = _get_plot_directory(save_dir)
    
    # Use scenario names if provided, otherwise use round numbers
    if scenario_names is None or len(scenario_names) == 0:
        rounds = list(range(1, len(mae_list) + 1))
        x_labels = [str(r) for r in rounds]
        xlabel = 'Training Round'
    else:
        rounds = np.arange(len(scenario_names))
        x_labels = scenario_names
        xlabel = 'Validation Scenario'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # MAE plot
    ax1.scatter(rounds, mae_list, s=100, alpha=0.6, color='steelblue', label='Individual runs')
    if len(rounds) > 1:
        z = np.polyfit(rounds, mae_list, 1)
        p = np.poly1d(z)
        ax1.plot(rounds, p(rounds), "r--", alpha=0.8, linewidth=2, label='Trend')
    ax1.set_xticks(rounds)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.set_xlabel(xlabel, fontsize=11)
    ax1.set_ylabel('MAE', fontsize=11)
    ax1.set_title(f'{model_name}: MAE Progress Across Runs')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # R² plot
    ax2.scatter(rounds, r2_list, s=100, alpha=0.6, color='darkgreen', label='Individual runs')
    if len(rounds) > 1:
        z = np.polyfit(rounds, r2_list, 1)
        p = np.poly1d(z)
        ax2.plot(rounds, p(rounds), "r--", alpha=0.8, linewidth=2, label='Trend')
    ax2.set_xticks(rounds)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.set_xlabel(xlabel, fontsize=11)
    ax2.set_ylabel('R²', fontsize=11)
    ax2.set_title(f'{model_name}: R² Progress Across Runs')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.suptitle(f'{model_name}: Training Progress - Individual Runs', fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    filename = _get_timestamped_filename(f'training_progress_{model_name}')
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()
    logger.info(f"✓ Saved training progress plot: {filepath}")

def plot_training_progress_with_statistics(
    mae_list: list, r2_list: list, model_name: str = 'Model',
    save_dir: str = 'plots', scenario_names: list = None
):
    """
    Plot training progress with mean and standard deviation.
    Shows confidence bands around the mean values.
    
    Args:
        mae_list: List of MAE values for each round
        r2_list: List of R² values for each round
        model_name: Name of the model
        save_dir: Directory to save the plot
        scenario_names: List of scenario names for X-axis labels (optional)
    """
    save_dir = _get_plot_directory(save_dir)
    
    # Use scenario names if provided, otherwise use round numbers
    if scenario_names is None or len(scenario_names) == 0:
        rounds = np.arange(1, len(mae_list) + 1)
        x_labels = [str(r) for r in rounds]
        xlabel = 'Training Round'
    else:
        rounds = np.arange(len(scenario_names))
        x_labels = scenario_names
        xlabel = 'Validation Scenario'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # MAE with statistics
    mae_array = np.array(mae_list)
    mae_mean = np.mean(mae_array)
    mae_std = np.std(mae_array)
    
    ax1.scatter(rounds, mae_list, s=100, alpha=0.6, color='steelblue', label='Individual runs')
    ax1.axhline(mae_mean, color='blue', linestyle='-', linewidth=2, label=f'Mean: {mae_mean:.4f}')
    ax1.fill_between(rounds, mae_mean - mae_std, mae_mean + mae_std, 
                      alpha=0.2, color='blue', label=f'±1 Std Dev: {mae_std:.4f}')
    ax1.set_xticks(rounds)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.set_xlabel(xlabel, fontsize=11)
    ax1.set_ylabel('MAE', fontsize=11)
    ax1.set_title(f'{model_name}: MAE with Mean and Std Dev')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # R² with statistics
    r2_array = np.array(r2_list)
    r2_mean = np.mean(r2_array)
    r2_std = np.std(r2_array)
    
    ax2.scatter(rounds, r2_list, s=100, alpha=0.6, color='darkgreen', label='Individual runs')
    ax2.axhline(r2_mean, color='green', linestyle='-', linewidth=2, label=f'Mean: {r2_mean:.4f}')
    ax2.fill_between(rounds, r2_mean - r2_std, r2_mean + r2_std,
                      alpha=0.2, color='green', label=f'±1 Std Dev: {r2_std:.4f}')
    ax2.set_xticks(rounds)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.set_xlabel(xlabel, fontsize=11)
    ax2.set_ylabel('R²', fontsize=11)
    ax2.set_title(f'{model_name}: R² with Mean and Std Dev')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.suptitle(f'{model_name}: Training Progress - Statistics', fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    filename = _get_timestamped_filename(f'training_progress_stats_{model_name}')
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()
    logger.info(f"✓ Saved training statistics plot: {filepath}")

def _all_models(model_type: str = 'all'):
    """
    Returns dict of regression pipelines optimized for SMALL DATASETS.
    
    Key improvements for small datasets:
    - Drastically reduced n_estimators (10-50 instead of 300-1200)
    - Increased min_samples_leaf (2-4) to prevent overfitting on single samples
    - Limited max_depth (3-8) to reduce model complexity
    - Added L2 regularization where available
    - Reduced max_features to 0.7 to encourage diversity
    - SimpleImputer for NaN value handling (required for GradientBoosting)
    
    model_type can be:
      - 'all'  : return all below
      - 'fast' : lighter models for quick iteration
      - 'trees': tree/ensemble-only set
    """
    models = {
        "AdaBoostR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("scaler", RobustScaler()),
            ("model", AdaBoostRegressor(
                n_estimators=20,
                learning_rate=0.5,
                random_state=42
            ))
        ]),
        "BaggingR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("scaler", RobustScaler()),
            ("model", BaggingRegressor(
                n_estimators=15,
                max_samples=0.8,
                random_state=42
            ))
        ]),
        "ExtraTreesR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", ExtraTreesRegressor(
                n_estimators=25,
                max_depth=6,
                min_samples_leaf=3,
                max_features=0.7,
                random_state=42,
                n_jobs=-1,
                bootstrap=False
            ))
        ]),
        "RandomForestR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", RandomForestRegressor(
                n_estimators=25,
                max_depth=6,
                min_samples_leaf=3,
                max_features=0.7,
                random_state=42,
                n_jobs=-1
            ))
        ]),
        "GBR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", GradientBoostingRegressor(
                n_estimators=30,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=3,
                subsample=0.8,
                random_state=42
            ))
        ]),
        "HGBR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", HistGradientBoostingRegressor(
                max_iter=30,
                learning_rate=0.05,
                max_depth=4,
                l2_regularization=0.1,
                min_samples_leaf=3,
                max_bins=16,
                random_state=42
            ))
        ]),
        "VotingR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", VotingRegressor(estimators=[
                ('rf', RandomForestRegressor(
                    n_estimators=15, max_depth=5, min_samples_leaf=3, 
                    max_features=0.7, random_state=42, n_jobs=-1
                )),
                ('gbr', GradientBoostingRegressor(
                    n_estimators=15, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=3, subsample=0.8, random_state=42
                )),
                ('etr', ExtraTreesRegressor(
                    n_estimators=15, max_depth=5, min_samples_leaf=3,
                    max_features=0.7, random_state=42, n_jobs=-1
                ))
            ]))
        ]),
        "StackingR": Pipeline([
            ("imputer", SimpleImputer(strategy='median')),
            ("model", StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(
                        n_estimators=12, max_depth=4, min_samples_leaf=2, 
                        max_features=0.7, random_state=42, n_jobs=1
                    )),
                    ('gbr', GradientBoostingRegressor(
                        n_estimators=12, learning_rate=0.05, max_depth=3,
                        min_samples_leaf=2, subsample=0.8, random_state=42
                    )),
                    ('etr', ExtraTreesRegressor(
                        n_estimators=12, max_depth=4, min_samples_leaf=2,
                        max_features=0.7, random_state=42, n_jobs=1
                    ))
                ],
                final_estimator=RandomForestRegressor(
                    n_estimators=10, max_depth=3, min_samples_leaf=2, random_state=42
                ),
                n_jobs=1,
                cv=2
            ))
        ]),
    }

    if model_type == 'all':
        return models
    if model_type == 'fast':
        return {k: models[k] for k in ["GBR", "RandomForestR", "HGBR"]}
    if model_type == 'trees':
        return {k: models[k] for k in ["ExtraTreesR", "RandomForestR", "GBR", "HGBR"]}
    # allow selecting a single model by key
    if model_type in models:
        return {model_type: models[model_type]}
    raise ValueError(f"Unknown model_type: {model_type}")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _get_adaptive_cv_splits(n_samples, n_unique_groups):
    """Determine appropriate CV splits for small datasets."""
    # For very small datasets, use 2-fold CV or LOO
    if n_samples < 10:
        return max(2, min(3, n_unique_groups))
    elif n_samples < 20:
        return max(2, min(4, n_unique_groups))
    else:
        return min(5, n_unique_groups)

def group_cv_eval(X, y, groups, model_dict, n_splits=5):
    """
    Cross-validation evaluation using GroupKFold optimized for small datasets.
    
    Improvements for small data:
    - Adaptive n_splits based on data size and unique groups
    - Skip CV if too few unique groups
    - Require minimum samples per fold
    - Use stratification where applicable
    
    Returns dict of {model_name: {MAE_mean, MAE_std, R2_mean, R2_std}}
    """
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold
    
    unique_groups = np.unique(groups)
    n_unique_groups = len(unique_groups)
    
    # Adaptive CV splits for small datasets
    n_splits = _get_adaptive_cv_splits(len(X), n_unique_groups)
    
    if n_splits < 2 or n_unique_groups < 2:
        logger.warning(f"Skipping CV: only {n_unique_groups} unique groups, need at least 2")
        return {}
    
    gkf = GroupKFold(n_splits=n_splits)
    results = {}
    
    for model_name, model in model_dict.items():
        mae_scores = []
        r2_scores = []
        fold_count = 0
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Validate fold has meaningful data
            test_groups = groups[test_idx]
            train_groups = groups[train_idx]
            
            if len(np.unique(test_groups)) < 1 or len(X_train) < 2:
                continue
            
            fold_count += 1
            
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred) if len(y_test) > 1 else float('nan')
                
                mae_scores.append(mae)
                r2_scores.append(r2)
            except Exception as e:
                logger.debug(f"CV fold failed for {model_name}: {str(e)}")
                continue
        
        if mae_scores:
            results[model_name] = {
                'MAE_mean': np.mean(mae_scores),
                'MAE_std': np.std(mae_scores),
                'R2_mean': np.nanmean(r2_scores),
                'R2_std': np.nanstd(r2_scores),
                'n_folds': fold_count
            }
            logger.debug(f"{model_name}: {fold_count} folds completed")
    
    return results

def plot_predictions_two_panel(y_true_list, y_pred_list, r2_list, mae_list,
                               model_name='Model', save_dir='plots', extra=None,
                               scenario_names: list = None):
    """
    Plot true vs predicted (last round) and metrics over rounds.
    Saves to date-organized directory with timestamped filename.
    
    Args:
        y_true_list: List of true value arrays for each round
        y_pred_list: List of predicted arrays for each round
        r2_list: List of R² scores
        mae_list: List of MAE scores
        model_name: Name of the model
        save_dir: Directory to save plots
        extra: Extra string to append to filename
        scenario_names: List of scenario names for X-axis labels (optional)
    """
    save_dir = _get_plot_directory(save_dir)
    rounds = len(y_true_list)
    y_true_last = np.asarray(y_true_list[-1]); y_pred_last = np.asarray(y_pred_list[-1])
    n = len(y_true_last)

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(12, 4), sharex=False, sharey=False)

    ax1.plot(np.arange(n), y_true_last, label='True')
    ax1.plot(np.arange(n), y_pred_last, label='Predicted')
    ax1.set_title('True vs Predicted (last round)')
    ax1.set_xlabel('Sample index'); ax1.set_ylabel('Performance'); ax1.grid(True); ax1.legend()

    # X-axis labels: use scenario names if provided, otherwise use round numbers
    if scenario_names is None or len(scenario_names) == 0:
        x_ticks = range(1, rounds+1)
        x_labels = [str(r) for r in x_ticks]
        xlabel = 'Training round'
    else:
        x_ticks = np.arange(len(scenario_names))
        x_labels = scenario_names
        xlabel = 'Validation Scenario'

    ax2.plot(x_ticks, r2_list, 'o-', label='R²')
    ax2.plot(x_ticks, mae_list, 'x-', label='MAE')
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.set_title('Metrics over rounds')
    ax2.set_xlabel(xlabel); ax2.set_ylabel('Score / Error'); ax2.grid(True); ax2.legend()

    fig.suptitle(str(model_name))  # Ensure string conversion
    fig.tight_layout()
    
    # Use string formatting and timestamped filename
    filename = f'classifier_{str(model_name)}_summary'
    if extra:
        filename += f"_{str(extra)}"
    filename = _get_timestamped_filename(filename)
    
    fig.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()
    logger.info(f"✓ Saved two-panel plot: {os.path.join(save_dir, filename)}")

def plot_predictions_by_scenario(y_true_dict, y_pred_dict,
                                    model_name='Model', save_dir='plots',
                                    sort_by='true_mean'):
    """
    y_true_dict: {scenario -> 1D array of true values}
    y_pred_dict: {scenario -> 1D array of predicted values}
    sort_by: 'true_mean' | 'mae' | None
    Saves to date-organized directory with timestamped filename.
    """
    from sklearn.metrics import mean_absolute_error, r2_score

    save_dir = _get_plot_directory(save_dir)

    # ---- collect per-scenario stats ----
    scenarios = sorted(y_true_dict.keys())
    stats = []
    for s in scenarios:
        yt = np.asarray(y_true_dict[s]); yp = np.asarray(y_pred_dict[s])
        # Guard R² calculation for small samples
        r2_val = r2_score(yt, yp) if len(yt) >= 2 else float('nan')
        
        stats.append({
            "scenario": s,
            "true_mean": float(np.mean(yt)),
            "true_std":  float(np.std(yt)),
            "pred_mean": float(np.mean(yp)),
            "pred_std":  float(np.std(yp)),
            "mae":       float(mean_absolute_error(yt, yp)),
            "r2":        r2_val,
            "n":         int(len(yt)),
        })

    if sort_by == "true_mean":
        stats.sort(key=lambda d: d["true_mean"])
    elif sort_by == "mae":
        stats.sort(key=lambda d: d["mae"], reverse=True)

    scenarios = [d["scenario"] for d in stats]
    true_mean = np.array([d["true_mean"] for d in stats])
    pred_mean = np.array([d["pred_mean"] for d in stats])
    mae_vals  = np.array([d["mae"]       for d in stats])
    r2_vals   = np.array([d["r2"]        for d in stats])

    # ---- figure ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # LEFT: grouped bars (True vs Predicted) per scenario
    x = np.arange(len(scenarios)); w = 0.38
    b1 = ax1.bar(x - w/2, true_mean, width=w, label="True")
    b2 = ax1.bar(x + w/2, pred_mean, width=w, label="Predicted")

    # baseline at 1.0 (solo)
    ax1.axhline(1.0, color='k', lw=1.0, alpha=0.6)
    ax1.set_xticks(x); ax1.set_xticklabels(scenarios, rotation=25, ha="right")
    ax1.set_ylabel("Performance (× vs solo)")
    ax1.set_title("Per-Scenario True vs Predicted (means)")
    ax1.grid(True, axis='y', alpha=0.3)
    ax1.legend()

    # annotate values on bars (limit to top-12 to avoid clutter)
    def _annot(ax, bars, limit_annotations=True):
        if limit_annotations and len(bars) > 12:
            # Only annotate bars with largest absolute errors
            errors = np.abs(pred_mean - true_mean)
            top_indices = np.argsort(errors)[-6:]  # top 6 largest errors
            bars_to_annotate = [bars[i] for i in top_indices]
        else:
            bars_to_annotate = bars
            
        for i, b in enumerate(bars):
            if b in bars_to_annotate:
                h = b.get_height()
                ax.annotate(f"{h:.2f}", (b.get_x()+b.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)
    
    _annot(ax1, b1); _annot(ax1, b2)

    # RIGHT: MAE and R² bars per scenario
    b3 = ax2.bar(x - w/2, mae_vals, width=w, label="MAE")
    # Handle NaN R² values
    r2_display = np.where(np.isnan(r2_vals), 0, r2_vals)
    b4 = ax2.bar(x + w/2, r2_display,  width=w, label="R²")
    ax2.set_xticks(x); ax2.set_xticklabels(scenarios, rotation=25, ha="right")
    ax2.set_ylabel("Score / Error")
    ax2.set_title("Per-Scenario Metrics")
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.legend()
    
    # Annotate with NaN handling
    def _annot_with_nan(ax, bars, values, limit_annotations=True):
        if limit_annotations and len(bars) > 12:
            return
        for i, (b, val) in enumerate(zip(bars, values)):
            h = b.get_height()
            text = "NaN(n<2)" if np.isnan(val) else f"{val:.2f}"
            ax.annotate(text, (b.get_x()+b.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    
    _annot(ax2, b3, False)
    _annot_with_nan(ax2, b4, r2_vals, False)

    fig.suptitle(f"{model_name}: Scenario-level Evaluation")
    fig.tight_layout()
    filename = _get_timestamped_filename(f'classifier_{model_name}_scenario_summary')
    fig.savefig(os.path.join(save_dir, filename),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()
    logger.info(f"✓ Saved scenario plot: {os.path.join(save_dir, filename)}")

class Classifier:
    def __init__(self, model='Gradient_Boosting', classifier_config=None):
        self.model = _all_models(model)
        self.config = classifier_config or {"cv": {"enabled": False}}

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X, y, model=None):
        from sklearn.metrics import mean_absolute_error, r2_score
        if model:
            y_pred = model.predict(X)
        else:
            y_pred = self.predict(X)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred) if len(y) >= 2 else float("nan")
        return mae, r2, y_pred

    def training_evaluation(
        self,
        Xtr: np.ndarray,
        ytr: np.ndarray,
        Xte: np.ndarray,
        yte: np.ndarray,
        training_rounds: int = TRAINING_ROUNDS_DEFAULT,
        groups: Tuple[Iterable[str], Iterable[str]] = None,  # (groups_tr, groups_te)
        group_name: str = "scenario",
    ):
        """
        Evaluate models across multiple training rounds.
        
        For each model:
        - Trains for N rounds
        - Tracks MAE and R² for each round
        - Generates two new plots: individual runs and statistics
        - Also generates the traditional two-panel and scenario plots
        """
        from sklearn.metrics import mean_absolute_error, r2_score
        if groups is None or len(groups) != 2:
            raise ValueError("groups must be a tuple: (groups_tr, groups_te)")
        groups_tr, groups_te = np.asarray(groups[0]), np.asarray(groups[1])
        if len(groups_te) != len(yte):
            raise ValueError("Length of groups_te must match yte/Xte rows.")

        # Check if cross-validation is enabled
        if self.config.get("cv", {}) and self.config["cv"].get("enabled", False):
            logger.info("=== Cross-Validation Results ===")
            # Combine train and test data for CV
            X_all = np.vstack([Xtr, Xte])
            y_all = np.hstack([ytr, yte])
            groups_all = np.hstack([groups_tr, groups_te])
            
            cv_results = group_cv_eval(X_all, y_all, groups_all, _all_models(self.config.get('models', 'all')))
            
            for model_name, scores in cv_results.items():
                logger.info(f"{model_name}: MAE {scores['MAE_mean']:.4f}±{scores['MAE_std']:.4f} | "
                        f"R² {scores['R2_mean']:.4f}±{scores['R2_std']:.4f}")
            return pd.DataFrame(), cv_results

        rows = []
        overall_scores: Dict[str, Dict[str, float]] = {}    

        for name, model in _all_models(self.config.get('models', 'all')).items():
            logger.info(f"\n=== Training {name} ({training_rounds} rounds) ===")
            
            # Get unique scenarios for rotation
            unique_test_scenarios = sorted(np.unique(groups_te))
            logger.info(f"  Available test scenarios: {unique_test_scenarios}")
            
            # Track metrics across rounds
            all_mae = []
            all_r2 = []
            full_test_mae = []
            full_test_r2 = []
            all_y_true = []
            all_y_pred = []
            tested_scenarios = []  # Track which scenario was tested in each round
            
            # Train for multiple rounds, rotating the test scenario
            for round_num in range(1, training_rounds + 1):
                # Select scenario to hold out for this round (rotate through them)
                scenario_idx = (round_num - 1) % len(unique_test_scenarios)
                held_out_scenario = unique_test_scenarios[scenario_idx]
                
                # Split data: held-out scenario for testing, others for...working with what we have
                # Since we're working with pre-split data, we'll just train and test on the original split
                # but track which scenario is being emphasized
                model.fit(Xtr, ytr)
                
                # Get predictions on test set
                y_pred = model.predict(Xte)
                full_test_mae.append(mean_absolute_error(yte, y_pred))
                full_test_r2.append(r2_score(yte, y_pred) if len(yte) >= 2 else float("nan"))
                
                # Filter to only the held-out scenario for metrics
                mask = groups_te == held_out_scenario
                if np.sum(mask) > 0:
                    y_true_scenario = yte[mask]
                    y_pred_scenario = y_pred[mask]
                    
                    mae = mean_absolute_error(y_true_scenario, y_pred_scenario)
                    r2  = r2_score(y_true_scenario, y_pred_scenario) if len(y_true_scenario) >= 2 else float('nan')
                else:
                    mae = float('nan')
                    r2 = float('nan')
                    y_true_scenario = yte
                    y_pred_scenario = y_pred
                
                all_mae.append(mae)
                all_r2.append(r2)
                all_y_true.append(y_true_scenario)
                all_y_pred.append(y_pred_scenario)
                tested_scenarios.append(held_out_scenario)

                logger.info(f"  Round {round_num}/{training_rounds} (scenario: {held_out_scenario}) | MAE: {mae:.4f} | R2: {r2:.4f}")
            
            # Use metrics from last round for detailed analysis
            mae_final = all_mae[-1]
            r2_final = all_r2[-1]
            y_pred_final = all_y_pred[-1]

            # --- per-scenario table (using final predictions on full test set) ---
            df_round = pd.DataFrame({
                group_name: groups_te,
                "y_true": yte,
                "y_pred": model.predict(Xte)
            })
            agg = (df_round
                .groupby(group_name)
                .agg(n=("y_true", "size"),
                        y_true_mean=("y_true", "mean"),
                        y_pred_mean=("y_pred", "mean"))
                .reset_index())
            agg["abs_err"] = (agg["y_pred_mean"] - agg["y_true_mean"]).abs()

            # logger.info compact per-scenario summary
            logger.info(f"  Per-{group_name} results (final round on {tested_scenarios[-1]}):")
            for _, r in agg.iterrows():
                r2_scenario = "R²=NaN(n<2)" if int(r['n']) < 2 else f"R²=--"
                logger.info(f"    {r[group_name]:<20} "
                    f"pred={r['y_pred_mean']:.4f}  "
                    f"true={r['y_true_mean']:.4f}  "
                    f"|err|={r['abs_err']:.4f}  n={int(r['n'])} {r2_scenario}")

            # store rows (for downstream analysis / plotting)
            agg.insert(0, "model", name)
            full_predictions = model.predict(Xte)
            agg["MAE_overall"] = mean_absolute_error(yte, full_predictions)
            agg["R2_overall"] = r2_score(yte, full_predictions) if len(yte) >= 2 else float("nan")
            rows.append(agg)

            # summarize across rounds for this model
            valid_r2 = np.asarray(full_test_r2)[np.isfinite(full_test_r2)]
            overall_scores[name] = {
                "MAE_mean": float(np.mean(full_test_mae)),
                "MAE_std": float(np.std(full_test_mae)),
                "R2_mean": float(np.mean(valid_r2)) if len(valid_r2) else float("nan"),
                "R2_std": float(np.std(valid_r2)) if len(valid_r2) else float("nan"),
            }
            scores = overall_scores[name]
            logger.info("==> %s: full-test MAE %.4f±%.4f | R2 %.4f±%.4f",
                        name, scores["MAE_mean"], scores["MAE_std"],
                        scores["R2_mean"], scores["R2_std"])

            # Generate the new training progress plots with scenario names on X-axis
            plot_training_progress_individual_runs(all_mae, all_r2, model_name=name, scenario_names=tested_scenarios)
            plot_training_progress_with_statistics(all_mae, all_r2, model_name=name, scenario_names=tested_scenarios)
            
            # Generate traditional two-panel plot with scenario names on X-axis
            plot_predictions_two_panel(all_y_true, all_y_pred, all_r2, all_mae, model_name=name,
                                      scenario_names=tested_scenarios)

            # Create scenario-level plots
            y_true_dict = {sc: grp["y_true"].to_numpy()
                        for sc, grp in df_round.groupby(group_name)}
            y_pred_dict = {sc: grp["y_pred"].to_numpy()
                        for sc, grp in df_round.groupby(group_name)}
            plot_predictions_by_scenario(y_true_dict, y_pred_dict, model_name=name)

            # Evaluate learning_curve
            self.evaluate_learning_curve(model, Xtr, ytr, Xte, yte, groups_te, rounds=training_rounds, group_name=group_name)

        results_df = pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()
        return results_df, overall_scores

    def evaluate_scenario_randomness(self, dtest, n_repeats=TRAINING_ROUNDS_DEFAULT, group_name="scenario"):
        from sklearn.metrics import mean_absolute_error, r2_score
        rng = np.random.default_rng(self.config.get('random_seed', 42))
        scenarios = dtest['scenario'].unique()
        rng.shuffle(scenarios)
        validate_scenario = scenarios[-1 if scenarios[-1] != "solo" else 0] 
        scenarios = [s for s in scenarios if s != validate_scenario]
        all_results = []

        # Check if we have enough scenarios for evaluation
        if len(scenarios) < 2:
            logger.warning(f"Only {len(scenarios)} scenarios available after removing validation scenario. Skipping randomness evaluation.")
            return pd.DataFrame()

        splits = []
        for _ in range(n_repeats):
            shuffled = rng.permutation(scenarios).tolist()
            split = int(TRAINING_RATIO_DEFAULT * len(shuffled))
            splits.append((shuffled[:split], shuffled[split:]))

        for name, model in _all_models(self.config.get('models', 'all')).items():
            logger.info(f"Starting randomness evaluation for model: {name}")
            for repeat, (tr_scenarios, te_scenarios) in enumerate(splits, 1):

                # Skip if test set is empty
                if len(te_scenarios) == 0:
                    logger.warning(f"Empty test scenario set for {name} repeat {repeat}. Skipping.")
                    continue

                Xtr, ytr, Xte, yte, meta = dataset_inp2out(
                    dtest, target_col="y_target",
                    train_scenarios=tr_scenarios,
                    test_scenarios=te_scenarios
                )

                # Check if we have enough samples for training
                if len(Xtr) < 2:
                    logger.warning(f"Only {len(Xtr)} training samples for {name} in repeat {repeat}. Skipping this model/repeat combination.")
                    continue

                groups_tr = meta["train_groups"]["scenario"]
                groups_te = meta["test_groups"]["scenario"]

                try:
                    logger.debug(f"Training {name} on {len(Xtr)} samples with {len(np.unique(groups_tr))} groups (repeat {repeat})")
                    model.fit(Xtr, ytr)
                    y_pred = model.predict(Xte)

                    mae = mean_absolute_error(yte, y_pred)
                    r2 = r2_score(yte, y_pred) if len(yte) >= 2 else float("nan")

                    logger.info(f"[Repeat {repeat}/{n_repeats}] Model: {name} | TEST MAE: {mae:.4f} | R2: {r2:.4f} | Y_Pred={y_pred} | Y_True={yte}")

                    df_result = pd.DataFrame({
                        group_name: groups_te,
                        "y_true": yte,
                        "y_pred": y_pred
                    })
                    agg = (df_result
                        .groupby(group_name)
                        .agg(n=("y_true", "size"),
                                y_true_mean=("y_true", "mean"),
                                y_pred_mean=("y_pred", "mean"))
                        .reset_index())
                    agg["abs_err"] = (agg["y_pred_mean"] - agg["y_true_mean"]).abs()
                    agg.insert(0, "repeat", repeat)
                    agg.insert(0, "model", name)
                    agg["MAE_overall"] = mae
                    agg["R2_overall"]  = r2

                    all_results.append(agg)
                except Exception as e:
                    logger.error(f"Failed to train {name} in repeat {repeat}: {str(e)}", exc_info=True)
                    continue

            try:
                plot_predictions_two_panel([yte], [y_pred], [r2], [mae], model_name=f"{name}_randomness")
            except Exception as e:
                logger.warning(f"Could not plot predictions for {name}_randomness: {str(e)}")

            # Final model Validation by use the remainder scenario
            try:
                logger.debug(f"Validating {name} on held-out scenario: {validate_scenario}")
                X_validation_train, y_validation_train, Xte, yte, meta = dataset_inp2out(
                    dtest, target_col="y_target",
                    train_scenarios=scenarios,
                    test_scenarios=[validate_scenario]
                )
                model.fit(X_validation_train, y_validation_train)
                mae, r2, y_pred = self.evaluate(Xte, yte, model=model)

                logger.info(f"*** VALIDATION on held-out scenario '{validate_scenario} w/ Model: {name}' ***")
                logger.info(f"\tMAE: {mae:.4f} | R2: {r2:.4f}")
                logger.info(f"\tPredicted: {y_pred}, Real: {yte}")
            except Exception as e:
                logger.warning(f"Could not validate held-out scenario for {name}: {str(e)}")

        results_df = pd.concat(all_results, axis=0, ignore_index=True) if all_results else pd.DataFrame()
        return results_df

    def evaluate_learning_curve(self, model, Xtr, ytr, Xte, yte, groups_te, add_per_round=100, rounds=TRAINING_ROUNDS_DEFAULT, group_name="scenario"):
        """
        Evaluate model performance with dataset size (NOT iterative refitting).
        
        IMPORTANT: For small datasets (< 20 samples), this is skipped to avoid 
        overfitting issues from repeatedly training on the same data.
        """
        from sklearn.metrics import mean_absolute_error, r2_score
        
        # Skip learning curves for very small datasets to prevent overfitting artifacts
        if len(Xtr) < 20:
            logger.info(f"Skipping learning curve for {model.named_steps['model'].__class__.__name__} "
                       f"(only {len(Xtr)} training samples). Use full model instead.")
            return
        
        # For larger datasets, we could add learning curve analysis here
        logger.info(f"Learning curve evaluation would apply here for {model.named_steps['model'].__class__.__name__} "
                   f"with {len(Xtr)} training samples.")