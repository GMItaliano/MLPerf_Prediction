import numpy as np
import os
import sys
import pandas as pd

# Add parent directory to path so we can import logger_setup
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Libraries models and preprocessing
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit, cross_val_score, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Models
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge

# validation
from sklearn.model_selection import LearningCurveDisplay
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


## LOGGING SETUP
from logger_setup import get_logger
logger = get_logger("forecast_trainer")

def _prepare_data(dataset):
    # df_event = tidy per-event DataFrame (across selected training scenarios)
    meta_cols = {"bench","benchmark","scenario","event","t","cfg_other_vm"} & set(dataset.columns)
    
    # Add feature engineering before extracting features
    dataset = _engineer_features(dataset.copy())
    
    y = dataset["expected_ev_data"].to_numpy()

    # features: everything numeric except y + metadata
    feature_cols = [c for c in dataset.columns if c not in meta_cols and c != "expected_ev_data"]
    X_df = dataset[feature_cols]
    
    # Remove constant features that provide no information
    constant_cols = []
    for col in X_df.columns:
        if X_df[col].nunique() <= 1:
            constant_cols.append(col)
    
    if constant_cols:
        logger.info(f"Removing constant features: {constant_cols}")
        X_df = X_df.drop(columns=constant_cols)
    
    X = X_df.to_numpy()

    # groups to avoid leakage: one group per scenario (or per benchmark::scenario)
    groups = (dataset["benchmark"].astype(str) + "::" + dataset["scenario"].astype(str)) \
            if "benchmark" in dataset.columns else dataset["scenario"].astype(str)
    
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info(f"Target range: [{y.min():.2f}, {y.max():.2f}], mean: {y.mean():.2f}")
    
    return X, y, groups

def _engineer_features(df: pd.DataFrame,
                       train_scenarios: set | list | None = None,
                       quiet_q=(0.10, 0.25),
                       min_floor=1.0):
    df = df.copy()

    # --- base safe columns ---
    for col in ("solo_ev", "cc_interf", "cc_solo"):
        if col not in df.columns:
            df[col] = 0.0
    if "cc_ratio" not in df.columns:
        df["cc_ratio"] = df["cc_interf"] / (df["cc_solo"] + 1e-6)

    # --- interactions / competition ---
    df["solo_cc_interaction"]    = df["solo_ev"] * df["cc_interf"]
    df["solo_ratio_interaction"] = df["solo_ev"] * df["cc_ratio"]
    df["cc_intensity"]           = df["cc_interf"] * df["cc_ratio"]
    df["cc_competition_level"]   = df["cc_interf"] / (df["cc_solo"] + 1e-6)
    df["cc_balance"]             = (df["cc_interf"] - df["cc_solo"]) / (df["cc_interf"] + df["cc_solo"] + 1e-6)
    df["solo_to_cc_ratio"]       = df["solo_ev"] / (df["cc_interf"] + 1e-6)

    # --- group-wise causal time features (use transform to keep alignment) ---
    g = df.groupby("scenario", group_keys=False)

    df["solo_ev_ma3"]   = g["solo_ev"].transform(lambda s: s.rolling(3,  min_periods=1).mean())
    df["solo_ev_ma7"]   = g["solo_ev"].transform(lambda s: s.rolling(7,  min_periods=1).mean())
    df["solo_ev_std3"]  = g["solo_ev"].transform(lambda s: s.rolling(3,  min_periods=2).std()).fillna(0.0)
    df["solo_ev_d1"]    = g["solo_ev"].transform(lambda s: s.diff()).fillna(0.0)
    df["solo_ev_energy5"]= g["solo_ev"].transform(lambda s: s.diff().pow(2).rolling(5, min_periods=2).sum()).fillna(0.0)
    df["solo_slope5"]   = g["solo_ev"].transform(lambda s: (s - s.shift(5)) / 5.0).fillna(0.0)
    df["solo_ev_pct"]   = g["solo_ev"].transform(lambda s: s.pct_change()).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    df["solo_ev_lag1"]  = g["solo_ev"].transform(lambda s: s.shift(1)).fillna(0.0)
    df["solo_ev_lag2"]  = g["solo_ev"].transform(lambda s: s.shift(2)).fillna(0.0)

    # cc_interf is often constant per scenario; keep the change only if it varies:
    cc_change = g["cc_interf"].transform(lambda s: s.diff()).fillna(0.0)
    training_mask = df["scenario"].isin(train_scenarios) if train_scenarios is not None else slice(None)
    if cc_change.loc[training_mask].abs().sum() > 0:
        df["cc_interf_change"] = cc_change
    # else: omit; it will be removed as constant

    # --- quiet-regime flags computed from *training* scenarios and ignoring zeros ---
    if train_scenarios is not None:
        base = df.loc[df["scenario"].isin(train_scenarios), "solo_ev"]
    else:
        base = df["solo_ev"]
    base_pos = base[base > 0]  # exclude zeros so τ>0
    if len(base_pos) == 0:
        tau10 = tau25 = float(min_floor)
    else:
        q10, q25 = quiet_q
        tau10 = float(max(base_pos.quantile(q10), min_floor))
        tau25 = float(max(base_pos.quantile(q25), min_floor))

    df["low5"]  = (df["solo_ev_ma3"] < tau10).astype(int)
    df["low25"] = (df["solo_ev_ma7"] < tau25).astype(int)

    # --- optional coarse non-linearity flags (global) ---
    training_rows = df if train_scenarios is None else df.loc[df["scenario"].isin(train_scenarios)]
    q75_solo = float(training_rows["solo_ev"].quantile(0.75))
    q75_cc = float(training_rows["cc_interf"].quantile(0.75))
    df["solo_ev_high"]   = (df["solo_ev"]   > q75_solo).astype(int)
    df["cc_interf_high"] = (df["cc_interf"] > q75_cc).astype(int)

    # --- sanitize ---
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0.0, inplace=True)
    return df


def _training_data(dataset, train_scenarios=None, test_scenarios=None):
    # Apply feature engineering to the full dataset first
    if set(train_scenarios or []) & set(test_scenarios or []):
        raise ValueError("Training and test scenarios must be disjoint")
    dataset = _engineer_features(dataset.copy(), train_scenarios=train_scenarios)
    
    df_event_train = dataset[dataset["scenario"].isin(train_scenarios)].reset_index(drop=True)
    df_event_test  = dataset[dataset["scenario"].isin(test_scenarios)].reset_index(drop=True)

    # Build matrices for train
    meta_cols = {"bench","benchmark","scenario","event","t","cfg_other_vm"} & set(df_event_train.columns)
    feature_cols = [c for c in df_event_train.columns if c not in meta_cols and c != "expected_ev_data"]
    
    # Remove constant features
    X_df = df_event_train[feature_cols]
    constant_cols = []
    for col in X_df.columns:
        if X_df[col].nunique() <= 1:
            constant_cols.append(col)
    
    if constant_cols:
        feature_cols = [c for c in feature_cols if c not in constant_cols]
    
    X_tr = df_event_train[feature_cols].to_numpy()
    y_tr = df_event_train["expected_ev_data"].to_numpy()
    groups_tr = (df_event_train["benchmark"].astype(str) + "::" + df_event_train["scenario"].astype(str)) \
                if "benchmark" in df_event_train.columns else df_event_train["scenario"].astype(str)
    
    logger.info(f"Training with {len(feature_cols)} features after engineering")

    if not df_event_test.empty:
        missing = [c for c in feature_cols if c not in df_event_test.columns]
        if missing:
            # create missing columns as 0.0 to keep column order stable
            for c in missing:
                df_event_test[c] = 0.0

        X_te_df = df_event_test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_te = df_event_test["expected_ev_data"].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        X_te = X_te_df.to_numpy(dtype=float)
        groups_te = (df_event_test["benchmark"].astype(str) + "::" + df_event_test["scenario"].astype(str)) \
                    if "benchmark" in df_event_test.columns else df_event_test["scenario"].astype(str)

    return df_event_test, X_tr, y_tr, groups_tr, (X_te, y_te, groups_te) if not df_event_test.empty else (None, None, None)

def compute_sample_weights(df, q_high=0.95, min_w=0.25, max_w=3.0, lam=1.0):
    """
    Heavier weight where the solo signal is informative.
    w = min_w when solo_ev == 0; otherwise 1 + lam * (solo_ev / q95), clipped.
    """
    solo = df["solo_ev"].to_numpy()
    q95 = np.quantile(solo[~np.isnan(solo)], q_high) if np.any(np.isfinite(solo)) else 1.0
    q95 = max(q95, 1e-9)
    w = np.where(solo <= 0.0, min_w, 1.0 + lam * (solo / q95))
    return np.clip(w, min_w, max_w)

def _unique_preserve(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def refine_param_grid(best_params, expand=(2.0, 2.0, 2.0)):
    """
    Tiny grid around the current best. Handles gamma mixing (float vs 'scale'/'auto')
    without sorting across types.
    """
    def around_num(x, span):
        x = float(x)
        a = max(x / span, 1e-8)
        b = x
        c = x * span
        return [a, b, c]

    # Pull bests (with sane fallbacks)
    Cb  = float(best_params.get("model__C", 10.0))
    Eb  = float(best_params.get("model__epsilon", 0.01))
    Gb  = best_params.get("model__gamma", "scale")

    # Numeric gamma seed (if Gb is str, use a small numeric probe)
    Gn = float(Gb) if isinstance(Gb, (int, float)) else 0.1

    C_list = sorted(set(around_num(Cb, expand[0])))
    E_list = sorted(set(around_num(Eb, expand[1])))

    # Build gamma grid: numerics sorted; strings appended; no cross-type sorting
    G_num  = sorted(set(around_num(Gn, expand[2])))
    G_str  = []
    if isinstance(Gb, str):
        # keep the best string gamma, and also consider the other common option
        # (ensures we search both string modes when appropriate)
        if Gb == "scale":
            G_str = ["scale", "auto"]
        elif Gb == "auto":
            G_str = ["auto", "scale"]
        else:
            G_str = [Gb, "scale", "auto"]

    G_list = _unique_preserve(G_num + G_str)

    return {
        "model__C": C_list,
        "model__epsilon": E_list,
        "model__gamma": G_list,
    }


class ForecastTrainer:
    def __init__(self, model="svr", model_base=("rbf", "scale"), param_grid=None):
        # build estimator - Use Random Forest as default since it performs better
        if model == "svr":
            est = SVR(kernel=model_base[0], gamma=model_base[1], shrinking=True)
        elif model == "krr":
            est = KernelRidge(kernel=model_base[0], gamma=model_base[1])
        elif model == "rf":
            from sklearn.ensemble import RandomForestRegressor
            est = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, min_samples_split=10,
                                        oob_score=True)
        else:
            raise ValueError("Unsupported model type")

        # Use different preprocessing based on model type
        from sklearn.preprocessing import RobustScaler
        if model in ["svr", "krr"]:
            self.pipeline = Pipeline([
                ("scaler", RobustScaler()),  
                ("model", est)
            ])
        else:
            # Tree-based models don't need scaling
            self.pipeline = Pipeline([("model", est)])
        
        # Better parameter grids for each model type
        if model == "svr":
            self.param_grid = param_grid or {
                "model__C": [10.0, 100.0, 1000.0],        
                "model__epsilon": [1.0, 10.0, 50.0, 100.0],  # Larger epsilon for large targets
                "model__gamma": ["scale", "auto", 0.001, 0.01],             
            }
        elif model == "rf":
            self.param_grid = param_grid or {
                "model__n_estimators": [50, 100, 200],
                "model__max_depth": [10, 15, 20, None],
                "model__min_samples_split": [5, 10, 20],
            }
        else:
            self.param_grid = param_grid or {}
            
        self.search = None

    def _change_param_grid(self):
        # Only refine parameters if we're using SVR, otherwise keep original grid
        if hasattr(self.search.best_estimator_.named_steps['model'], 'C'):
            # This is SVR - use the original refinement
            new_grid = refine_param_grid(self.search.best_params_, expand=(2.0, 2.0, 2.0))
        else:
            # This is Random Forest or other - create a refined grid around best params
            best_params = self.search.best_params_
            new_grid = {}
            
            # Refine Random Forest parameters
            if 'model__n_estimators' in best_params:
                n_est = best_params['model__n_estimators']
                new_grid['model__n_estimators'] = [max(50, n_est-50), n_est, n_est+50]
            
            if 'model__max_depth' in best_params:
                depth = best_params['model__max_depth']
                if depth is not None:
                    new_grid['model__max_depth'] = [max(5, depth-5), depth, depth+5]
                else:
                    new_grid['model__max_depth'] = [15, 20, 25]
            
            if 'model__min_samples_split' in best_params:
                split = best_params['model__min_samples_split']
                new_grid['model__min_samples_split'] = [max(2, split-5), split, split+5]
        
        self.param_grid = new_grid
        return new_grid

    def data2train(self, dataset, train_scenarios, test_scenarios):
        df_event_test, X_tr, y_tr, groups_tr, (X_te, y_te, groups_te) = _training_data(dataset, train_scenarios, test_scenarios)
        return df_event_test, X_tr, y_tr, groups_tr, (X_te, y_te, groups_te)

    def fit_cv(self, X, y, groups, sample_weight=None):
        # Use fewer CV folds if we have limited groups
        n_groups = len(set(groups))
        cv_folds = min(3, n_groups)  # Use 3-fold CV or fewer if we have few groups
        logger.info(f"Using {cv_folds}-fold CV with {n_groups} groups")
        
        cv = GroupKFold(n_splits=cv_folds)
        self.search = GridSearchCV(
            estimator=self.pipeline,
            param_grid=self.param_grid,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
            return_train_score=True,
            verbose=1  # Add some verbosity to see progress
        )
        fit_kwargs = {}
        if sample_weight is not None:
            # pass weights to the final step inside the pipeline
            fit_kwargs["model__sample_weight"] = sample_weight
        
        logger.info(f"Fitting model with X shape: {X.shape}, y range: [{y.min():.2f}, {y.max():.2f}]")
        self.search.fit(X, y, groups=groups, **fit_kwargs)
        
        logger.info(f"Best parameters: {self.search.best_params_}")
        logger.info(f"Best CV score (neg MAE): {self.search.best_score_:.2f}")
        
        return self.search

    def predict(self, X):
        est = self.search.best_estimator_ if self.search else self.pipeline
        return est.predict(X)

    def evaluate(self, X, y):
        y_hat = self.predict(X)
        mae = mean_absolute_error(y, y_hat)
        r2 = r2_score(y, y_hat)
        mse = mean_squared_error(y, y_hat)

        plot_df = pd.DataFrame({
            "y_true": y,
            "y_pred": y_hat
        })
        plot_df.plot(kind='line', title='True vs Predicted Values', xlabel='Sample Index', ylabel='Value')

        logger.info(f"Evaluation details:")
        logger.info(f"  MAE: {mae:.2f}, R2: {r2:.4f}, MSE: {mse:.2f}, oob_score: {getattr(self.search.best_estimator_.named_steps['model'], 'oob_score_', 'N/A')}")
        logger.info(f"  Predictions range: [{y_hat.min():.2f}, {y_hat.max():.2f}]")
        logger.info(f"  Targets range: [{y.min():.2f}, {y.max():.2f}]")
        logger.info(f"  Prediction mean: {y_hat.mean():.2f}, Target mean: {y.mean():.2f}")
        
        return {"MAE": mae, "R2": r2, "MSE": mse}

def plot_predictions_per_round(model, X_test, y_test, round_number, ax):
    """
    Plots the final predictions of the model against the true values for a given round.

    Args:
        model: The trained scikit-learn model with a predict method.
        X_test: The test data features.
        y_test: The true labels for the test data.
        round_number: The current training round number.
        ax: The matplotlib axes object to draw the plot on.
    """
    import matplotlib.pyplot as plt


    # Get the predictions from the model
    y_pred = model.predict(X_test)

    # Calculate the range for the plot axes to ensure it's square
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plot_range = [min_val - 0.1, max_val + 0.1]

    # Create the scatter plot
    ax.scatter(y_test, y_pred, alpha=0.7, label='Predictions', color='dodgerblue')

    # Plot the perfect prediction line (y=x)
    ax.plot(plot_range, plot_range, 'r--', label='Perfect Prediction')

    # Add labels and title
    ax.set_title(f'Predictions for Round {round_number}', fontsize=12)
    ax.set_xlabel('True Values (y_test)')
    ax.set_ylabel('Predicted Values (y_pred)')
    ax.set_xlim(plot_range)
    ax.set_ylim(plot_range)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    ax.set_aspect('equal', adjustable='box') # Ensure a square plot