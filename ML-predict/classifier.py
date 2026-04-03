import os
import numpy as np
import pandas as pd
from typing import Tuple, Iterable, Dict, Any

# Regressor versions
from sklearn.ensemble import (
    AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
    RandomForestRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, VotingRegressor, StackingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import GroupKFold

from dataset.create_dataset import dataset_inp2out

from logger_setup import setup_logger
logger = setup_logger("classifier", log_file="classifier.log")

TRAINING_ROUNDS_DEFAULT = 5
TRAINING_RATIO_DEFAULT = 0.8

def _all_models(model_type: str = 'all'):
    """
    Returns a dict of regression pipelines for continuous performance degradation.
    
    Tree-based models use relaxed hyperparameters (min_samples_leaf=1, max_depth=None)
    to enable learning on small datasets where strict constraints would force
    constant predictions. No scaling for tree models as they handle mixed features well.
    
    model_type can be:
      - 'all'  : return all below
      - 'fast' : lighter models for quick iteration
      - 'trees': tree/ensemble-only set
    """
    models = {
        "AdaBoostR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", AdaBoostRegressor(n_estimators=300, random_state=42))
        ]),
        "BaggingR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", BaggingRegressor(n_estimators=200, random_state=42))
        ]),
        "ExtraTreesR": Pipeline([
            ("model", ExtraTreesRegressor(
                n_estimators=600, max_depth=None, min_samples_leaf=1,
                max_features="sqrt", random_state=42, n_jobs=-1, bootstrap=False
            ))
        ]),
        "RandomForestR": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=600, max_depth=None, min_samples_leaf=1,
                max_features="sqrt", random_state=42, n_jobs=-1
            ))
        ]),
        "GBR": Pipeline([
            ("model", GradientBoostingRegressor(
                n_estimators=1200, learning_rate=0.1, max_depth=3, random_state=42
            ))
        ]),
        "HGBR": Pipeline([
            ("model", HistGradientBoostingRegressor(
                max_iter=1200, 
                learning_rate=0.1,  # Increased learning rate
                max_depth=6,        # Limited depth for small data
                l2_regularization=0.0,  # No regularization
                min_samples_leaf=1,
                max_bins=32,        # Reduced bins for small datasets
                random_state=42
            ))
        ]),
        "VotingR": Pipeline([
            ("model", VotingRegressor(estimators=[
                ('rf', RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1)),
                ('gbr', GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=42)),
                ('etr', ExtraTreesRegressor(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1))
            ]))
        ]),
        "StackingR": Pipeline([
            ("model", StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=1, random_state=42, n_jobs=-1)),
                    ('gbr', GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)),
                    ('etr', ExtraTreesRegressor(n_estimators=200, max_depth=8, min_samples_leaf=1, random_state=42, n_jobs=-1))
                ],
                final_estimator=RandomForestRegressor(  # Switch to RF as final estimator
                    n_estimators=100, max_depth=6, min_samples_leaf=1, random_state=42
                ),
                n_jobs=-1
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

def group_cv_eval(X, y, groups, model_dict, n_splits=5):
    """
    Cross-validation evaluation using GroupKFold to avoid data leakage across scenarios.
    
    Uses GroupKFold because scenario-level holdout prevents overfitting to specific
    interference patterns that shouldn't generalize across different workload combinations.
    
    Returns dict of {model_name: {MAE_mean, MAE_std, R2_mean, R2_std}}
    """
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold
    
    unique_groups = np.unique(groups)
    n_splits = min(n_splits, len(unique_groups))
    
    if n_splits < 2:
        logger.info(f"Warning: Only {len(unique_groups)} unique groups, cannot perform CV")
        return {}
    
    gkf = GroupKFold(n_splits=n_splits)
    results = {}
    
    for model_name, model in model_dict.items():
        mae_scores = []
        r2_scores = []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Check if test fold has at least 2 scenarios
            test_groups = groups[test_idx]
            if len(np.unique(test_groups)) < 2:
                continue
                
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred) if len(y_test) > 1 else float('nan')
            
            mae_scores.append(mae)
            r2_scores.append(r2)
        
        if mae_scores:
            results[model_name] = {
                'MAE_mean': np.mean(mae_scores),
                'MAE_std': np.std(mae_scores),
                'R2_mean': np.nanmean(r2_scores),
                'R2_std': np.nanstd(r2_scores)
            }
    
    return results

def plot_predictions_two_panel(y_true_list, y_pred_list, r2_list, mae_list,
                               model_name='Model', save_dir='plots', extra=None):
    os.makedirs(save_dir, exist_ok=True)
    rounds = len(y_true_list)
    y_true_last = np.asarray(y_true_list[-1]); y_pred_last = np.asarray(y_pred_list[-1])
    n = len(y_true_last)

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(12, 4), sharex=False, sharey=False)

    ax1.plot(np.arange(n), y_true_last, label='True')
    ax1.plot(np.arange(n), y_pred_last, label='Predicted')
    ax1.set_title('True vs Predicted (last round)')
    ax1.set_xlabel('Sample index'); ax1.set_ylabel('Performance'); ax1.grid(True); ax1.legend()

    ax2.plot(range(1, rounds+1), r2_list, 'o-', label='R²')
    ax2.plot(range(1, rounds+1), mae_list, 'x-', label='MAE')
    ax2.set_title('Metrics over rounds')
    ax2.set_xlabel('Training round'); ax2.set_ylabel('Score / Error'); ax2.grid(True); ax2.legend()

    fig.suptitle(str(model_name))  # Ensure string conversion
    fig.tight_layout()
    
    # Use string formatting to avoid bytes issues
    filename = f'{str(model_name)}_summary'
    if extra:
        filename += f"_{str(extra)}"
    filename += '.png'
    
    fig.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()

def plot_predictions_by_scenario(y_true_dict, y_pred_dict,
                                     model_name='Model', save_dir='plots',
                                     sort_by='true_mean'):
    """
    y_true_dict: {scenario -> 1D array of true values}
    y_pred_dict: {scenario -> 1D array of predicted values}
    sort_by: 'true_mean' | 'mae' | None
    """
    from sklearn.metrics import mean_absolute_error, r2_score

    os.makedirs(save_dir, exist_ok=True)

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
    fig.savefig(os.path.join(save_dir, f"{model_name}_scenario_summary.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()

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
        r2 = r2_score(y, y_pred)
        return mae, r2, y_pred

    def training_evaluation(
        self,
        Xtr: np.ndarray,
        ytr: np.ndarray,
        Xte: np.ndarray,
        yte: np.ndarray,
        training_rounds: int = TRAINING_ROUNDS_DEFAULT,  # Simplified: single training round
        groups: Tuple[Iterable[str], Iterable[str]] = None,  # (groups_tr, groups_te)
        group_name: str = "scenario",
    ):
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
            
            cv_results = group_cv_eval(X_all, y_all, groups_all, _all_models('all'))
            
            for model_name, scores in cv_results.items():
                logger.info(f"{model_name}: MAE {scores['MAE_mean']:.4f}±{scores['MAE_std']:.4f} | "
                        f"R² {scores['R2_mean']:.4f}±{scores['R2_std']:.4f}")
            return pd.DataFrame(), cv_results

        rows = []
        overall_scores: Dict[str, Dict[str, float]] = {}    

        for name, model in _all_models('all').items():
            # Single training round (no repeated fitting with same hyperparams)
            model.fit(Xtr, ytr)
            y_pred = model.predict(Xte)

            # --- overall metrics ---
            mae = mean_absolute_error(yte, y_pred)
            r2  = r2_score(yte, y_pred)

            logger.info(f"Model: {name} | TEST MAE: {mae:.4f} | R2: {r2:.4f}")

            # --- per-scenario table ---
            df_round = pd.DataFrame({
                group_name: groups_te,
                "y_true": yte,
                "y_pred": y_pred
            })
            agg = (df_round
                .groupby(group_name)
                .agg(n=("y_true", "size"),
                        y_true_mean=("y_true", "mean"),
                        y_pred_mean=("y_pred", "mean"))
                .reset_index())
            agg["abs_err"] = (agg["y_pred_mean"] - agg["y_true_mean"]).abs()

            # logger.info compact per-scenario summary
            logger.info(f"  Per-{group_name} results:")
            for _, r in agg.iterrows():
                r2_scenario = "R²=NaN(n<2)" if int(r['n']) < 2 else f"R²=--"
                logger.info(f"    {r[group_name]:<20} "
                    f"pred={r['y_pred_mean']:.4f}  "
                    f"true={r['y_true_mean']:.4f}  "
                    f"|err|={r['abs_err']:.4f}  n={int(r['n'])} {r2_scenario}")

            # store rows (for downstream analysis / plotting)
            agg.insert(0, "model", name)
            agg["MAE_overall"] = mae
            agg["R2_overall"]  = r2
            rows.append(agg)

            # summarize across rounds for this model
            overall_scores[name] = {
                "MAE_mean": float(mae),
                "MAE_std":  0.0,  # Single round
                "R2_mean":  float(r2),
                "R2_std":   0.0,  # Single round
            }
            logger.info(f"==> {name}: MAE {mae:.4f} | R2 {r2:.4f}")
            
            plot_predictions_two_panel([yte], [y_pred], [r2], [mae], model_name=name)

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
        scenarios = dtest['scenario'].unique()
        np.random.shuffle(scenarios)
        validate_scenario = scenarios[-1 if scenarios[-1] != "solo" else 0] 
        scenarios = [s for s in scenarios if s != validate_scenario]
        all_results = []

        for name, model in _all_models('all').items():
            for repeat in range(1, n_repeats + 1):
                np.random.shuffle(scenarios)
                split = int(TRAINING_RATIO_DEFAULT * len(scenarios))
                tr_scenarios = scenarios[:split]
                te_scenarios = scenarios[split:]

                Xtr, ytr, Xte, yte, meta = dataset_inp2out(
                    dtest, target_col="y_target",
                    train_scenarios=tr_scenarios,
                    test_scenarios=te_scenarios
                )
                groups_tr = meta["train_groups"]["scenario"]
                groups_te = meta["test_groups"]["scenario"]

                
                model.fit(Xtr, ytr)
                y_pred = model.predict(Xte)

                mae = mean_absolute_error(yte, y_pred)
                r2  = r2_score(yte, y_pred)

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

            plot_predictions_two_panel([yte], [y_pred], [r2], [mae], model_name=f"{name}_randomness")

            # Final model Validation by use the remainder scenario
            _, _, Xte, yte, meta = dataset_inp2out(
                                                        dtest, target_col="y_target",
                                                        train_scenarios=scenarios,
                                                        test_scenarios=[validate_scenario]
                                                    )

            mae, r2, y_pred = self.evaluate(Xte, yte, model=model)

            logger.info(f"*** VALIDATION on held-out scenario '{validate_scenario} w/ Model: {name}' ***")
            logger.info(f"\tMAE: {mae:.4f} | R2: {r2:.4f}")
            logger.info(f"\tPredicted: {y_pred}, Real: {yte}")
            #####################################################

        results_df = pd.concat(all_results, axis=0, ignore_index=True) if all_results else pd.DataFrame()
        return results_df

    def evaluate_learning_curve(self, model, Xtr, ytr, Xte, yte, groups_te, add_per_round=100, rounds=TRAINING_ROUNDS_DEFAULT, group_name="scenario"):
        """
        Evaluate learning curves by progressively increasing model capacity.
        Only applies to models with n_estimators or max_iter parameters.
        """
        from sklearn.metrics import mean_absolute_error, r2_score
        
        # Check if the model supports capacity growth
        params = model.get_params()
        has_n_estimators = "model__n_estimators" in params
        has_max_iter = "model__max_iter" in params
        
        if not (has_n_estimators or has_max_iter):
            logger.info(f"Skipping learning curve for {model.named_steps['model'].__class__.__name__} as it does not support capacity growth.")
            return

        yhat = None  # Initialize to avoid UnboundLocalError
        
        for r in range(1, rounds + 1):
            # Grow the model capacity
            if has_n_estimators:
                base_estimators = 100 if r == 1 else model.get_params()["model__n_estimators"]
                new_estimators = base_estimators + (add_per_round if r > 1 else 0)
                model.set_params(model__n_estimators=new_estimators)
                capacity_param = f"n_estimators={new_estimators}"
            elif has_max_iter:
                base_iter = 200 if r == 1 else model.get_params()["model__max_iter"]
                new_iter = base_iter + (200 if r > 1 else 0)  # +200 per round for max_iter
                model.set_params(model__max_iter=new_iter)
                capacity_param = f"max_iter={new_iter}"
                
            model.fit(Xtr, ytr)
            yhat = model.predict(Xte)
            mae = mean_absolute_error(yte, yhat)
            r2 = r2_score(yte, yhat)
            logger.info(f"[Round {r} Learning Curve - {model.named_steps['model'].__class__.__name__}] {capacity_param} | MAE={mae:.4f} R2={r2:.4f}")

        # Plot results only if we have predictions
        if yhat is not None:
            df_round_last = pd.DataFrame({
                group_name: groups_te,
                "y_true": yte,
                "y_pred": yhat
            })
            y_true_dict = {sc: grp["y_true"].to_numpy() for sc, grp in df_round_last.groupby(group_name)}
            y_pred_dict = {sc: grp["y_pred"].to_numpy() for sc, grp in df_round_last.groupby(group_name)}

            plot_predictions_by_scenario(
                y_true_dict,
                y_pred_dict,
                model_name=f"{model.named_steps['model'].__class__.__name__}_learning_curve"
            )