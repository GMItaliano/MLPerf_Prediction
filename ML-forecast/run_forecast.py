import os
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

import yaml
import json

from forecastTrainer import ForecastTrainer, plot_predictions_per_round
from dataset._data_transform import data_transform
from dataset.create_dataset import DatasetCreator

def _forecast_config(file: str) -> dict:
    try:
        curr_path = os.path.dirname(os.path.abspath(__file__))
        file = os.path.join(curr_path, file)
        with open(file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading configuration file: {e}")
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


    def train_forecast(self, model_type, model_base, param_grid, df_event_data, training_rounds=1, learning_rate=0.4):
        print("Training forecast model...")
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
        #print(f" Validation scenario held out: {val_scenario}")

        import matplotlib.pyplot as plt

        for round in range(training_rounds):
            print(f" Round {round+1}/{training_rounds}")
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
            # print("  Training samples:", X_tr.shape, "Groups:", len(set(groups_tr)))

            search = ft.fit_cv(X_tr, y_tr, groups_tr)
            eval = ft.evaluate(X_tr, y_tr)
            print(f"  Train metrics: MAE={eval['MAE']}, R2={eval['R2']}, MSE={eval['MSE']}")

            if eval['R2'] < 0.99:
                new_grid = ft._change_param_grid()
                print("  Adjusted param grid for next round:", new_grid)

            # adjust param grid based on best params            
            
        # # evaluate
        # meta_cols = {"bench","benchmark","scenario","event","t","cfg_other_vm"} & set(df_event_test.columns)
        # X_te = df_event_test[[c for c in df_event_test.columns if c not in meta_cols and c != "expected_ev_data"]].to_numpy()
        # y_te = df_event_test["expected_ev_data"].to_numpy()

        # metrics = ft.evaluate(X_te, y_te)
        # print("  Evaluation completed.")
        # ft.plot_test_timeseries(df_event_test, target_mode="absolute", save_dir='plots', show=False)

        print("Held-out:", search)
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
        pred_metrics = self.train_forecast(model_type, model_base, param_grid, df_event)

        print("Forecasting completed. - Metrics:", pred_metrics)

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

    print("tested")