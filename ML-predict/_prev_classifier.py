import os
from xml.parsers.expat import model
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

from dataset.create_dataset import dataset_inp2out

TRAINING_ROUNDS_DEFAULT = 5
TRAINING_RATIO_DEFAULT = 0.9

def _all_models(model_type: str = 'all'):
    """
    Returns a dict of regression pipelines for continuous performance degradation.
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
            ("scaler", RobustScaler()),
            ("model", ExtraTreesRegressor(
                n_estimators=400, max_depth=12, min_samples_leaf=8, max_features=0.6,
                random_state=42, n_jobs=-1
            ))
        ]),
        "RandomForestR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", RandomForestRegressor(
                n_estimators=400, max_depth=12, min_samples_leaf=8, max_features=0.6,
                random_state=42, n_jobs=-1, warm_start=True
            ))
        ]),
        "GBR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=400, learning_rate=0.1, max_depth=3, random_state=42, warm_start=True
            ))
        ]),
        "HGBR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.1, max_depth=8, l2_regularization=1.0,
                random_state=42
            ))
        ]),
        "VotingR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", VotingRegressor(estimators=[
                ('rf', RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
                ('gbr', GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=42)),
                ('etr', ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1))
            ]))
        ]),
        "StackingR": Pipeline([
            ("scaler", RobustScaler()),
            ("model", StackingRegressor(
                estimators=[
                    ('rf', RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
                    ('gbr', GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=42)),
                    ('etr', ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1))
                ],
                final_estimator=HistGradientBoostingRegressor(
                    max_iter=400, learning_rate=0.1, max_depth=6, random_state=42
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

    fig.suptitle(model_name)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'{model_name}_summary{f"_{extra}" if extra else ""}.png'))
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
    import os, numpy as np, matplotlib.pyplot as plt
    from sklearn.metrics import mean_absolute_error, r2_score

    os.makedirs(save_dir, exist_ok=True)

    # ---- collect per-scenario stats ----
    scenarios = sorted(y_true_dict.keys())
    stats = []
    for s in scenarios:
        yt = np.asarray(y_true_dict[s]); yp = np.asarray(y_pred_dict[s])
        stats.append({
            "scenario": s,
            "true_mean": float(np.mean(yt)),
            "true_std":  float(np.std(yt)),
            "pred_mean": float(np.mean(yp)),
            "pred_std":  float(np.std(yp)),
            "mae":       float(mean_absolute_error(yt, yp)),
            "r2":        float(r2_score(yt, yp)),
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
    #n_vals    = np.array([d["n"]         for d in stats]) 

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

    # annotate values on bars
    def _annot(ax, bars):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x()+b.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    _annot(ax1, b1); _annot(ax1, b2)

    # RIGHT: MAE and R² bars per scenario
    b3 = ax2.bar(x - w/2, mae_vals, width=w, label="MAE")
    b4 = ax2.bar(x + w/2, r2_vals,  width=w, label="R²")
    ax2.set_xticks(x); ax2.set_xticklabels(scenarios, rotation=25, ha="right")
    ax2.set_ylabel("Score / Error")
    ax2.set_title("Per-Scenario Metrics")
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.legend()
    _annot(ax2, b3); _annot(ax2, b4)

    fig.suptitle(f"{model_name}: Scenario-level Evaluation")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f"{model_name}_scenario_summary.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    plt.clf()    # Add this to clear the figure

class Classifier:
    def __init__(self, model='Gradient_Boosting'):
        self.model = _all_models(model)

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
        training_rounds: int = TRAINING_ROUNDS_DEFAULT,
        groups: Tuple[Iterable[str], Iterable[str]] = None,  # (groups_tr, groups_te)
        group_name: str = "scenario",
    ):
        from sklearn.metrics import mean_absolute_error, r2_score
        if groups is None or len(groups) != 2:
            raise ValueError("groups must be a tuple: (groups_tr, groups_te)")
        groups_tr, groups_te = np.asarray(groups[0]), np.asarray(groups[1])
        if len(groups_te) != len(yte):
            raise ValueError("Length of groups_te must match yte/Xte rows.")

        rows = []
        overall_scores: Dict[str, Dict[str, float]] = {}    

        for name, model in _all_models('all').items():
            all_mae, all_r2 = [], []
            df_round_last = None

            for i in range(1, training_rounds + 1):
                # --- train / predict ---
                model.fit(Xtr, ytr)
                y_pred = model.predict(Xte)

                # --- overall metrics ---
                mae = mean_absolute_error(yte, y_pred)
                r2  = r2_score(yte, y_pred)
                all_mae.append(mae)
                all_r2.append(r2)

                logger.info(f"[{i}/{training_rounds}] Model: {name} | TEST MAE: {mae:.4f} | R2: {r2:.4f}")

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
                logger.info(f"  Per-{group_name} results (round {i}):")
                for _, r in agg.iterrows():
                    logger.info(f"    {r[group_name]:<20} "
                        f"pred={r['y_pred_mean']:.4f}  "
                        f"true={r['y_true_mean']:.4f}  "
                        f"|err|={r['abs_err']:.4f}  n={int(r['n'])}")

                # store rows (for downstream analysis / plotting)
                agg.insert(0, "round", i)
                agg.insert(0, "model", name)
                agg["MAE_overall"] = mae
                agg["R2_overall"]  = r2
                rows.append(agg)

                df_round_last = df_round

            # summarize across rounds for this model
            overall_scores[name] = {
                "MAE_mean": float(np.mean(all_mae)),
                "MAE_std":  float(np.std(all_mae)),
                "R2_mean":  float(np.mean(all_r2)),
                "R2_std":   float(np.std(all_r2)),
            }
            logger.info(f"==> {name}: MAE {overall_scores[name]['MAE_mean']:.4f}±{overall_scores[name]['MAE_std']:.4f} | "
                f"R2 {overall_scores[name]['R2_mean']:.4f}±{overall_scores[name]['R2_std']:.4f}")
            
            plot_predictions_two_panel([yte], [y_pred], [r2], [mae], model_name=name)

            if df_round_last is not None:
                y_true_dict = {sc: grp["y_true"].to_numpy()
                            for sc, grp in df_round_last.groupby(group_name)}
                y_pred_dict = {sc: grp["y_pred"].to_numpy()
                            for sc, grp in df_round_last.groupby(group_name)}
                plot_predictions_by_scenario(y_true_dict, y_pred_dict, model_name=name)

            # Evaluate learning_curve
            self.evaluate_learning_curve(model, Xtr, ytr, Xte, yte, groups_te, rounds=training_rounds, group_name=group_name)

        results_df = pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()

        # Optional: if you still want to plot across rounds using your helper
        # plot_predictions expects lists of arrays; we can pass overall vectors if you prefer.
        # Example (single last model/round):

        return results_df, overall_scores
    
    def evaluate_scenario_randomness(self, dtest, n_repeats=TRAINING_ROUNDS_DEFAULT, group_name="scenario"):
        from sklearn.metrics import mean_absolute_error, r2_score
        scenarios = dtest['scenario'].unique()
        np.random.shuffle(scenarios)
        validate_scenario = scenarios[-1]  # hold out one scenario for validation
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

                logger.info(f"[Repeat {repeat}/{n_repeats}] Model: {name} | TEST MAE: {mae:.4f} | R2: {r2:.4f}")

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

    def evaluate_learning_curve(self, model, Xtr, ytr, Xte, yte, groups_te, add_per_round=50, rounds=TRAINING_ROUNDS_DEFAULT, group_name="scenario"):
        from sklearn.metrics import mean_absolute_error, r2_score
        
        # Check if the model has 'n_estimators' before proceeding
        if "model__n_estimators" not in model.get_params():
            logger.info(f"Skipping learning curve for {model.named_steps['model'].__class__.__name__} as it does not support 'n_estimators'.")
            return

        for r in range(1, rounds + 1):
            # Grow the model
            current_estimators = model.get_params()["model__n_estimators"]
            if r > 1:
                new_estimators = current_estimators + add_per_round
                model.set_params(model__n_estimators=new_estimators)
                
            model.fit(Xtr, ytr)
            yhat = model.predict(Xte)
            mae = mean_absolute_error(yte, yhat)
            r2 = r2_score(yte, yhat)
            logger.info(f"[Round {r} Learning Curve - {model.named_steps['model'].__class__.__name__}] n_estimators={model.get_params()['model__n_estimators']} \n MAE={mae:.4f}  R2={r2:.4f}  Y_Pred={yhat}  Y_True={yte}")

        # After the loop, create the dictionaries for the last round's predictions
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