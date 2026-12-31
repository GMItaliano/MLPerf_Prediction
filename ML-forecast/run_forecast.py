import os
import sys
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

import yaml
import json

# Add parent directory to path so we can import logger_setup
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecastTrainer import ForecastTrainer, plot_predictions_per_round
from dataset._data_transform import data_transform
from dataset.create_dataset import DatasetCreator

from sklearn.metrics import mean_absolute_error, r2_score

from logger_setup import get_logger
logger = get_logger("run_forecast")

PLOTS_PATH = "plots"
if not os.path.exists(PLOTS_PATH):
    os.makedirs(PLOTS_PATH)

def _forecast_config(file: str) -> dict:
    try:
        curr_path = os.path.dirname(os.path.abspath(__file__))
        file = os.path.join(curr_path, file)
        with open(file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.info(f"Error loading configuration file: {e}")
        raise

def list_events_for_bench(dataset, bench):
    evs = set()
    for scen, ev_map in dataset[bench].items():
        evs |= set(ev_map.keys())
    return sorted(evs)

def make_df_event(dataset, bench, event, scenarios=None, dropna_target=True):
    """
    Stack all scenarios of `bench` for one `event` into a tidy DataFrame.
    Assumes each leaf DF already has columns like:
        t, ev_data, solo_ev, solo_ev_d1, solo_ev_r5, solo_ev_r25,
        expected_ev_data, cpu_count, cc_interf, cc_solo, sample_period, cc_ratio, cc_diff, cc_sum, (cfg_other_vm)
    """
    rows = []
    scen_iter = dataset[bench].items()
    for scen, ev_map in scen_iter:
        if scenarios is not None and scen not in scenarios:
            continue
        df = ev_map.get(event)
        if df is None or df.empty:
            continue
        tmp = df.sort_values("t").reset_index(drop=True).copy()
        tmp.insert(0, "event", event)
        tmp.insert(0, "scenario", scen)
        tmp.insert(0, "bench", bench)
        if dropna_target and "expected_ev_data" in tmp.columns:
            tmp = tmp[~tmp["expected_ev_data"].isna()]
        rows.append(tmp)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

def make_event_tables_by_bench(dataset, scenarios=None):
    """
    Returns: dict[bench][event] -> tidy DataFrame (all scenarios stacked for that bench+event).
    """
    out = {}
    for bench in dataset.keys():
        out[bench] = {}
        for ev in list_events_for_bench(dataset, bench):
            out[bench][ev] = make_df_event(dataset, bench, ev, scenarios=scenarios)
    return out


def model_testing():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import RobustScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.svm import SVR
    from sklearn.ensemble import HistGradientBoostingRegressor

    models = {
        "Random_Forest": RandomForestRegressor(n_estimators=800, max_depth=10),
        "Linear_Regression": Pipeline([
            ("scaler", RobustScaler()),
            ("model", LinearRegression())
        ]),
        "SVR_Improved": Pipeline([
            ("scaler", RobustScaler()),
            ("model", SVR(kernel='rbf', gamma='scale', C=100.0, epsilon=1))
        ]),
        "Extra_Trees": ExtraTreesRegressor(n_estimators=700, max_depth=10, min_samples_leaf=10, max_features=0.5),
        "Gradient_Boosting": Pipeline([
            ("scaler", RobustScaler()),
            ("model", GradientBoostingRegressor(n_estimators=800, max_depth=5, learning_rate=0.1))
        ]),
        "Hist_Gradient_Boosting": Pipeline([
            ("scaler", RobustScaler()),
            ("model", HistGradientBoostingRegressor(max_iter=800, max_depth=5, learning_rate=0.1))
        ]),
        # "DT_AdaBoost": Pipeline([
        #     ("scaler", RobustScaler()),
        #     ("model", AdaBoostRegressor(DecisionTreeRegressor(max_depth=5), n_estimators=300, random_state=42))
        # ])
    }
    return models


class ForecastPipeline:
    def __init__(self, dataset_config, forecast_config):
        self.dataset_config = dataset_config
        self.forecast_config = forecast_config
    
    def _load_data(self):
        temp_data = {}
        temp_config = {}
        for i, path in enumerate(self.dataset_config.get('input_dirs', [])):
            filename = os.path.basename(path)
            spec_evs = self.dataset_config['events'][i] if 'events' in self.dataset_config and i < len(self.dataset_config['events']) else None
            if spec_evs is None:
                spec_evs = []
            data, data_config = data_transform(path, spec_evs)
            temp_data[filename] = data
            temp_config[filename] = data_config
        
        return temp_data, temp_config

    def _prepare_datasets(self, temp_data, temp_config):
        ds = DatasetCreator(temp_data, temp_config,
                            target=self.dataset_config.get('target', 'absolute'),
                            w_short=self.dataset_config.get('window_short', 5),
                            w_long=self.dataset_config.get('window_long', 25),
                            training=self.dataset_config.get('training', True))
        
        return ds.overall_dataset()
    
    def _initialize_model(self):
        model_type = self.forecast_config.get('model_type', 'svr')
        model_base = self.forecast_config.get('model_base', ('rbf', 1.0))
        param_grid = self.forecast_config.get('param_grid', None)

        return model_type, model_base, param_grid

    def validate_forecast(self, name, model, df_event_data, training_rounds=1):
        logger.info("Validating Training forecast model...")
        ft = ForecastTrainer()

        # split
        scenarios_list = sorted(df_event_data['scenario'].unique()) # remove solo from scenarios_list
        scenarios_list = [s for s in scenarios_list if 'solo' not in s] # random shuffle scenarios_list
        np.random.seed(42)
        np.random.shuffle(scenarios_list)

        import matplotlib.pyplot as plt

        # if name == "Gradient_Boosting": 
        #     # Change number of rounds for increasingly better fit
        #     training_rounds = 10

        for round in range(training_rounds):
            logger.info(f" Round {round+1}/{training_rounds}")
            np.random.shuffle(scenarios_list)
            # split scenarios_list into train and test (80% train, 20% test)
            split_idx = int(0.9 * len(scenarios_list))
            train_scenarios = scenarios_list[:split_idx]
            test_scenarios = scenarios_list[split_idx:]

            logger.info(f" Train scenarios: {train_scenarios} \n Test scenarios: {test_scenarios}")
        
            # Retrain on the entire cumulative dataset
            _, X_tr, y_tr, groups_tr, (X_te, y_te, groups_te) = ft.data2train(df_event_data, set(train_scenarios), set(test_scenarios))

            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

            mae = mean_absolute_error(y_te, y_pred)  # MAE is symmetric, so this "works"
            r2  = r2_score(y_te, y_pred)  

            logger.info(f"-- Model: {name}, \t Test metrics: MAE={mae}, R2={r2}")

            idx = np.arange(len(y_te))  # sample number 0..N-1

            filename = f"{name}_validation_round{round+1}-{test_scenarios}_fit.png"
            plt.figure()
            plt.plot(idx, y_te,  label="target (test)", linewidth=1.5)
            plt.plot(idx, y_pred, label="prediction",   linewidth=1.5, linestyle="--")
            plt.xlabel("sample #"); plt.ylabel("target")
            plt.title(f"{name} – test fit\nMAE={mae:.2f}  R²={r2:.3f}")
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_PATH, filename))  # use your round var
            plt.close()


    def train_forecast(self, model_type, model_base, param_grid, df_event_data, training_rounds=1, learning_rate=0.4):
        logger.info("Training forecast model...")
        ft = ForecastTrainer(model_type, model_base=model_base, param_grid=param_grid)

        # split
        scenarios_list = sorted(df_event_data['scenario'].unique()) # remove solo from scenarios_list
        scenarios_list = [s for s in scenarios_list if 'solo' not in s] # random shuffle scenarios_list
        np.random.seed(42)
        np.random.shuffle(scenarios_list)
        # remove a scenario for validation
        # if len(scenarios_list) > 3:
        #     val_scenario = scenarios_list.pop(3)
        # else:
        #     val_scenario = scenarios_list.pop() if scenarios_list else "none"

        for round in range(training_rounds):
            logger.info(f" Round {round+1}/{training_rounds}")
            np.random.shuffle(scenarios_list)
            # split scenarios_list into train and test (80% train, 20% test)
            split_idx = int(0.8 * len(scenarios_list))
            train_scenarios = scenarios_list[:split_idx]
            test_scenarios = scenarios_list[split_idx:]

            if round == 0:
                cumulative_train_scenarios = set(train_scenarios)
            else:
                cumulative_train_scenarios.update(set(train_scenarios))
        
            # Retrain on the entire cumulative dataset
            _, X_tr, y_tr, groups_tr = ft.data2train(df_event_data, cumulative_train_scenarios, test_scenarios)

            #df_event_test, X_tr, y_tr, groups_tr = ft.data2train(df_event_data, set(train_scenarios), set(test_scenarios))
            # logger.info("  Training samples:", X_tr.shape, "Groups:", len(set(groups_tr)))

            search = ft.fit_cv(X_tr, y_tr, groups_tr)
            eval = ft.evaluate(X_tr, y_tr)
            logger.info(f"  Train metrics: MAE={eval['MAE']}, R2={eval['R2']}, MSE={eval['MSE']}")

            if eval['R2'] < 0.99:
                new_grid = ft._change_param_grid()
                logger.info("  Adjusted param grid for next round: %s", new_grid)

            # adjust param grid based on best params            
            
        # # evaluate
        # meta_cols = {"bench","benchmark","scenario","event","t","cfg_other_vm"} & set(df_event_test.columns)
        # X_te = df_event_test[[c for c in df_event_test.columns if c not in meta_cols and c != "expected_ev_data"]].to_numpy()
        # y_te = df_event_test["expected_ev_data"].to_numpy()

        # metrics = ft.evaluate(X_te, y_te)
        # logger.info("  Evaluation completed.")
        # ft.plot_test_timeseries(df_event_test, target_mode="absolute", save_dir='plots', show=False)

        logger.info("Search result: %s", search)
        return search

    def run_pipeline(self):
        # 1. Load data
        temp_data, temp_config = self._load_data()
        # 2. Prepare datasets
        dataset = self._prepare_datasets(temp_data, temp_config)

        # 3. Initialize model
        model_type, model_base, param_grid = self._initialize_model()

        # 4. Train or predict
        # if self.forecast_config.get('training', True):
        #     pred_timeseries, pred_metrics = self.train_forecast(model, param_grid, dataset['train'], dataset['test'])
        # else:
        #     pred_timeseries, pred_metrics = self.predict_forecast(model, param_grid, dataset['train'], dataset['test'])


        #! For loop over each grouped event in the dataset [[[[[[[TEST]]]]]]]
        bench = "clean_susanc_small"
        event = "dwr_pipe_stall"
        df_event = make_df_event(dataset, bench, event)
        #pred_metrics = self.train_forecast(model_type, model_base, param_grid, df_event)

        successful_models = 0
        for name, model in model_testing().items():
            logger.info(f"=== MODEL: {name} ===")
            try:
                self.validate_forecast(name, model, df_event, training_rounds=5)
                successful_models += 1
            except Exception:
                logger.exception("Model %s failed during training or validation", name)
        if successful_models == 0:
            raise RuntimeError("All forecast models failed")
            #! End for loop over each grouped event in the dataset [[[[[[[TEST]]]]]]
        #logger.info("Forecasting completed. - Metrics:", pred_metrics)

        #return pred_timeseries, pred_metrics

if __name__ == "__main__":
    #config = _forecast_config('config.yaml')
    #dataset = _dataset_organization(config.get('dataset', {}))
    config = _forecast_config('config.yaml')
    fp = ForecastPipeline(
        dataset_config=config.get('dataset', {}),
        forecast_config=config.get('forecast', {})
    )
    fp.run_pipeline()

    logger.info("tested")