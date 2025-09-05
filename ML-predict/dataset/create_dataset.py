import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple, Union

class DatasetCreator:
    """
    pm_data:        {bench -> {scenario -> DataFrame}} or {scenario -> DataFrame} (auto-wrapped)
    pm_data_config: {bench -> {scenario -> cfg_dict}}   or {scenario -> cfg_dict} (auto-wrapped)

    event-level target (training=True):
        target == "delta":     y_event[t] = (scenario_ev[t] - solo_ev[t]) / (solo_ev[t] + eps)
        target == "absolute":  y_event[t] = scenario_ev[t]

    NEW: scenario-level target (degradation relative to solo):
        y_scen = perf(bench, scenario) / perf(bench, "solo")   # solo baseline typically 1.0
        If classification: y_class = bin_index(y_scen) by thresholds.

    Notes:
    - Keeps your per-event datasets as-is (minor bugfix in validate_event).
    - Adds create_dataset_scenario_level(..) and overall_scenario_level_dataset(..).
    """

    def __init__(self, pm_data, pm_data_config, pm_expected_performance,
                 target: str = "delta", w_short: int = 5, w_long: int = 25,
                 eps: float = 1e-9, training: bool = True):
        self.training = training
        if training:
            assert target in ("delta", "absolute")
            self.target = target
        else:
            self.target = target  # harmless if not used
        self.pm_data = self._normalize(pm_data)
        self.pm_cfg  = self._normalize(pm_data_config)
        self.pm_expected_performance = pm_expected_performance
        self.wS, self.wL = w_short, w_long
        self.eps = eps
        self.bench_id = {}

    # ---------- hierarchy: event -> scenario -> benchmark -> overall ----------

    def create_dataset_event(self, bench: str, scenario: str, event: str) -> Optional[pd.DataFrame]:
        """Lowest level: build a DataFrame for one (bench, scenario, event)."""
        scen_map = self.pm_data.get(bench, {})
        solo_df  = self._num_df(scen_map.get("solo"))
        scen_df  = self._num_df(scen_map.get(scenario))
        if solo_df is None or scen_df is None or event not in solo_df.columns or event not in scen_df.columns:
            return None

        if bench not in self.bench_id:
            self.bench_id[bench] = len(self.bench_id) + 1

        # alignment
        L = min(len(solo_df), len(scen_df))
        if L == 0:
            return None

        # solo features for this event
        solo_ev = solo_df[event].to_numpy()[:L]
        solo_d1 = np.diff(np.concatenate([[solo_ev[0]], solo_ev]))[:L].astype(float)
        solo_rS = pd.Series(solo_ev).rolling(self.wS, min_periods=1).mean().to_numpy()[:L]
        solo_rL = pd.Series(solo_ev).rolling(self.wL, min_periods=1).mean().to_numpy()[:L]

        # scenario (other VM) features
        scen_ev = scen_df[event].to_numpy()[:L]
        vm_d1 = np.diff(np.concatenate([[scen_ev[0]], scen_ev]))[:L].astype(float)
        vm_rS = pd.Series(scen_ev).rolling(self.wS, min_periods=1).mean().to_numpy()[:L]
        vm_rL = pd.Series(scen_ev).rolling(self.wL, min_periods=1).mean().to_numpy()[:L]

        # derived deltas
        vm_diff    = scen_ev - solo_ev
        vm_ratio   = (scen_ev / (solo_ev + self.eps))
        vm_diff_rS = pd.Series(vm_diff).rolling(self.wS, min_periods=1).mean().to_numpy()[:L]
        vm_diff_rL = pd.Series(vm_diff).rolling(self.wL, min_periods=1).mean().to_numpy()[:L]

        # per-time-step target
        if self.training:
            if self.target == "absolute":
                y = scen_ev
            else:  # delta
                y = (scen_ev - solo_ev) / (solo_ev + self.eps)
        else:
            y = np.full(L, np.nan)

        # config columns (expanded)
        cfg_raw = (self.pm_cfg.get(bench, {}) or {}).get(scenario, {})
        cfg_cols = self._cfg_to_cols(cfg_raw)

        df_out = pd.DataFrame({
            "t": np.arange(L, dtype=int),
            "solo_ev": solo_ev,
            "solo_ev_d1": solo_d1,
            f"solo_ev_r{self.wS}": solo_rS,
            f"solo_ev_r{self.wL}": solo_rL,
            "bench_id": self.bench_id[bench],
            "vm_data": y,  # NOTE: this is the per-time-step target
            # Optionally expose scenario series for richer learners:
            "scen_ev": scen_ev,
            "vm_ratio": vm_ratio,
            "vm_diff": vm_diff,
            f"vm_diff_r{self.wS}": vm_diff_rS,
            f"vm_diff_r{self.wL}": vm_diff_rL,
        })

        if not self.training:
            del df_out["vm_data"]

        # attach config (constant per scenario; repeated per row)
        for k, v in cfg_cols.items():
            df_out[k] = v

        return df_out

    def create_dataset_scenario(self, bench: str, scenario: str) -> Dict[str, pd.DataFrame]:
        """Mid level: build datasets for all events of a given scenario."""
        out: Dict[str, pd.DataFrame] = {}
        scen_df = self._num_df(self.pm_data.get(bench, {}).get(scenario))
        solo_df = self._num_df(self.pm_data.get(bench, {}).get("solo"))
        if scen_df is None or solo_df is None:
            return out
        events = [e for e in scen_df.columns if e in solo_df.columns]
        for ev in events:
            dfev = self.create_dataset_event(bench, scenario, ev)
            if dfev is not None:
                out[ev] = dfev
        return out

    def create_dataset_benchmark(self, bench: str) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Higher level: build datasets for all scenarios and events in a bench."""
        out: Dict[str, Dict[str, pd.DataFrame]] = {}
        scen_map = self.pm_data.get(bench, {})
        for scenario in scen_map.keys():
            ds_scen = self.create_dataset_scenario(bench, scenario)
            if ds_scen:
                out[scenario] = ds_scen
        return out

    def overall_dataset(self) -> Dict[str, Dict[str, Dict[str, pd.DataFrame]]]:
        """Top level: all benches (event-level nested structure)."""
        return {bench: self.create_dataset_benchmark(bench) for bench in self.pm_data.keys()}

    # ---------- NEW: Scenario-level single-row dataset (aggregates over all events/time) ----------

    def create_dataset_scenario_level(self,
                                      bench: str,
                                      scenario: str,
                                      label_type: str = "regression",
                                      class_thresholds: Optional[List[float]] = None,
                                      per_event_aggs: Optional[List[str]] = None
                                     ) -> Optional[pd.DataFrame]:
        """
        Returns a single-row DataFrame with features aggregated across all events/time for (bench, scenario).

        Features (per event 'ev'):
          - sum_ratio_ev, mean_ratio_ev, std_ratio_ev, p95_ratio_ev, max_ratio_ev
          - sum_delta_ev, mean_delta_ev, std_delta_ev
          - sum_solo_ev, sum_scen_ev
        Plus cross-event aggregates:
          - l1_sum_delta = sum_e |sum_delta_ev|
          - l2_sum_delta = sqrt(sum_e (sum_delta_ev^2))
        Plus config features as before.

        Targets:
          - label_type == "regression": y = perf(bench, scenario) / perf(bench, "solo")
          - label_type == "classification": bins by 'class_thresholds' (ascending). Example:
                thresholds = [1.00, 1.10, 1.25, 1.50, np.inf]
                classes: 0:[1.00,1.10), 1:[1.10,1.25), 2:[1.25,1.50), 3:[1.50, inf)
        """
        scen_df = self._num_df(self.pm_data.get(bench, {}).get(scenario))
        solo_df = self._num_df(self.pm_data.get(bench, {}).get("solo"))
        if scen_df is None or solo_df is None:
            return None

        # intersect events
        events = [e for e in scen_df.columns if e in solo_df.columns]
        if not events:
            return None

        # default per-event aggregations included (names used below)
        if per_event_aggs is None:
            per_event_aggs = [
                "sum_ratio", "mean_ratio", "std_ratio", "p95_ratio", "max_ratio",
                "sum_delta", "mean_delta", "std_delta",
                "sum_solo", "sum_scen"
            ]

        # compute per-event aggregates
        feat: Dict[str, float] = {}
        sum_deltas = []

        for ev in events:
            x = solo_df[ev].to_numpy()
            y = scen_df[ev].to_numpy()
            L = min(len(x), len(y))
            if L == 0:
                continue
            x = x[:L]; y = y[:L]
            ratio = y / (x + self.eps)
            delta = (y - x) / (x + self.eps)

            if "sum_ratio" in per_event_aggs: feat[f"{ev}__sum_ratio"]  = float(np.sum(ratio))
            if "mean_ratio" in per_event_aggs: feat[f"{ev}__mean_ratio"] = float(np.mean(ratio))
            if "std_ratio" in per_event_aggs: feat[f"{ev}__std_ratio"]  = float(np.std(ratio))
            if "p95_ratio" in per_event_aggs: feat[f"{ev}__p95_ratio"]  = float(np.quantile(ratio, 0.95))
            if "max_ratio" in per_event_aggs: feat[f"{ev}__max_ratio"]  = float(np.max(ratio))

            if "sum_delta" in per_event_aggs:
                sdel = float(np.sum(delta))
                feat[f"{ev}__sum_delta"] = sdel
                sum_deltas.append(sdel)
            if "mean_delta" in per_event_aggs: feat[f"{ev}__mean_delta"] = float(np.mean(delta))
            if "std_delta" in per_event_aggs:  feat[f"{ev}__std_delta"]  = float(np.std(delta))

            if "sum_solo" in per_event_aggs: feat[f"{ev}__sum_solo"] = float(np.sum(x))
            if "sum_scen" in per_event_aggs: feat[f"{ev}__sum_scen"] = float(np.sum(y))

        # cross-event norms
        if sum_deltas:
            feat["xev__l1_sum_delta"] = float(np.sum(np.abs(sum_deltas)))
            feat["xev__l2_sum_delta"] = float(np.sqrt(np.sum(np.square(sum_deltas))))
        else:
            feat["xev__l1_sum_delta"] = 0.0
            feat["xev__l2_sum_delta"] = 0.0

        # config (constant per scenario)
        cfg_raw = (self.pm_cfg.get(bench, {}) or {}).get(scenario, {})
        cfg_cols = self._cfg_to_cols(cfg_raw)
        feat.update(cfg_cols)

        # identifiers
        feat["bench"] = bench
        feat["scenario"] = scenario

        # target from expected performance table
        perf_map = self.pm_expected_performance.get(bench, {})
        solo_perf = float(perf_map.get("solo", 1.0))
        scen_perf = float(perf_map.get(scenario, np.nan))
        y_reg = scen_perf / (solo_perf if solo_perf != 0 else 1.0)

        if label_type == "regression":
            feat["y_target"] = y_reg
        elif label_type == "classification":
            if class_thresholds is None:
                class_thresholds = [1.00, 1.10, 1.25, 1.50, np.inf]
            # map to bin index [0..K-1]
            # intervals: [thr[i], thr[i+1])
            cls = None
            for i in range(len(class_thresholds) - 1):
                lo, hi = class_thresholds[i], class_thresholds[i+1]
                if y_reg >= lo and y_reg < hi:
                    cls = i
                    break
            if cls is None:
                cls = len(class_thresholds) - 2
            feat["y_target"] = int(cls)
        else:
            raise ValueError("label_type must be 'regression' or 'classification'")

        return pd.DataFrame([feat])

    def overall_scenario_level_dataset(self,
                                       label_type: str = "regression",
                                       class_thresholds: Optional[List[float]] = None,
                                       per_event_aggs: Optional[List[str]] = None
                                      ) -> pd.DataFrame:
        """One row per (bench, scenario)."""
        rows = []
        for bench in self.pm_data.keys():
            for scenario in self.pm_data[bench].keys():
                if "solo" == scenario:
                    # Usually exclude solo from supervised training; keep if desired.
                    continue
                df_row = self.create_dataset_scenario_level(
                    bench, scenario,
                    label_type=label_type,
                    class_thresholds=class_thresholds,
                    per_event_aggs=per_event_aggs
                )
                if df_row is not None:
                    rows.append(df_row)
        return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()

    # ---------- utilities ----------

    def prepare_data_for_training(self, nested) -> pd.DataFrame:
        """Flatten nested dict into a tidy table with (bench, scenario, event, t, features, vm_data)."""
        rows = []
        for bench, scen_map in (nested or {}).items():
            for scenario, ev_map in (scen_map or {}).items():
                for ev, df in (ev_map or {}).items():
                    tmp = df.copy()
                    tmp.insert(0, "event", ev)
                    tmp.insert(0, "scenario", scenario)
                    tmp.insert(0, "bench", bench)
                    rows.append(tmp)
        return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()

    def print_schema(self, nested, max_items: int = 6) -> None:
        shown = 0
        for bench, scen_map in (nested or {}).items():
            for scenario, ev_map in (scen_map or {}).items():
                for ev, df in (ev_map or {}).items():
                    print(f"[{bench}]/{scenario}/{ev} -> {list(df.columns)}")
                    shown += 1
                    if shown >= max_items:
                        return

    # ---------- simple validation (bugfix: use 'vm_data' column) ----------

    def validate_event(self, bench: str, scenario: str, event: str) -> Optional[Dict[str, float]]:
        """
        Internal check that dataset rows align and that target reconstructs scenario from solo when target='delta'.
        Returns metrics: length, mae_recon (should be ~0), zero_rate_solo.
        """
        dfev = self.create_dataset_event(bench, scenario, event)
        if dfev is None or dfev.empty:
            return None

        scen_df = self._num_df(self.pm_data[bench][scenario])
        solo_df = self._num_df(self.pm_data[bench]["solo"])
        L = min(len(scen_df), len(solo_df))
        scen_vals = scen_df[event].to_numpy()[:L]
        solo_vals = solo_df[event].to_numpy()[:L]

        y = dfev["vm_data"].to_numpy()  # bugfix: used to be "expected_ev_data"
        if self.target == "absolute":
            recon = y
        else:
            recon = (1.0 + y) * solo_vals

        mae = float(np.mean(np.abs(recon - scen_vals))) if L > 0 else np.nan
        zero_rate_solo = float(np.mean(solo_vals == 0.0)) if L > 0 else np.nan
        return {"length": float(L), "mae_recon": mae, "zero_rate_solo": zero_rate_solo}

    # ---------- helpers ----------

    @staticmethod
    def _normalize(d):
        """Ensure nested form {bench->{scenario->obj}}. If flat, wrap as {'__single__': d}."""
        if d is None or not isinstance(d, dict) or not d:
            return {}
        first_val = next(iter(d.values()))
        if isinstance(first_val, dict) and (len(first_val) == 0 or isinstance(next(iter(first_val.values()), None), (pd.DataFrame, dict))):
            return d
        return {"__single__": d}

    @staticmethod
    def _num_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        return df.apply(pd.to_numeric, errors="coerce").fillna(0.0).reset_index(drop=True)

    @staticmethod
    def _cfg_to_cols(cfg: Dict[str, Any]) -> Dict[str, Any]:
        cpu = float(cfg.get("cpu_count", 0) or 0)
        ci  = cfg.get("cc_interf", None)
        cs  = cfg.get("cc_solo",  None)
        sp  = float(cfg.get("sample_period", 0) or 0)
        vm_num = int(cfg.get("vm_number", 1) or 1)
        def f(x, default=-1.0): return float(x) if isinstance(x, (int, float)) else default
        ci_f, cs_f = f(ci), f(cs)
        ratio = (ci_f / (cs_f + 1e-9)) if (ci_f >= 0 and cs_f > 0) else 0.0
        diff  = (ci_f - cs_f) if (ci_f >= 0 and cs_f >= 0) else 0.0
        summ  = (ci_f + cs_f) if (ci_f >= 0 and cs_f >= 0) else 0.0
        out = {
            "cpu_count": cpu,
            "cc_interf": ci_f,
            "cc_solo":   cs_f,
            "sample_period": sp,
            "cc_ratio":  ratio,
            "cc_diff":   diff,
            "cc_sum":    summ,
            "vm_number": vm_num,
        }
        if "other_vm" in cfg:
            out["cfg_other_vm"] = str(cfg["other_vm"])
        return out

from typing import Tuple, Iterable, Dict, Any

def dataset_inp2out(
    df: pd.DataFrame,
    target_col: str = "vm_data",
    train_scenarios: Iterable[str] = None,
    test_scenarios:  Iterable[str] = None,
    return_meta: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Split a tidy dataset into train/test by scenario. Returns X/y and (optionally) metadata:
      - resolved train/test scenario sets
      - row indices of each split
      - per-row scenario/bench labels (for inspection or Group* CV)
      - feature column list used
    """
    # --- checks
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in DataFrame.")
    if "scenario" not in df.columns:
        raise ValueError("DataFrame must contain a 'scenario' column.")

    all_scen = set(df["scenario"].astype(str).unique())

    tr_set = set(train_scenarios) if train_scenarios is not None else None
    te_set = set(test_scenarios)  if test_scenarios  is not None else None
    if tr_set is None and te_set is None:
        raise ValueError("Provide at least one of train_scenarios or test_scenarios.")
    if tr_set is None:
        tr_set = all_scen - te_set
    if te_set is None:
        te_set = all_scen - tr_set

    inter = tr_set & te_set
    if inter:
        raise ValueError(f"Train/Test scenario sets overlap: {sorted(inter)}")
    if not tr_set:
        raise ValueError("Empty training scenario set after resolution.")
    if not te_set:
        raise ValueError("Empty testing scenario set after resolution.")

    # --- features
    id_cols = {"bench", "scenario", "event", "t"}
    drop_cols = id_cols | {target_col}
    num_df = df.select_dtypes(include=[np.number])
    feature_cols = [c for c in num_df.columns if c not in drop_cols]
    if not feature_cols:
        raise ValueError("No numeric feature columns found after excluding id/target columns.")

    # --- masks & splits
    scen_str = df["scenario"].astype(str)
    tr_mask = scen_str.isin(tr_set)
    te_mask = scen_str.isin(te_set)

    Xtr = df.loc[tr_mask, feature_cols].to_numpy()
    ytr = df.loc[tr_mask, target_col].to_numpy()
    Xte = df.loc[te_mask, feature_cols].to_numpy()
    yte = df.loc[te_mask, target_col].to_numpy()

    if np.isnan(ytr).any() or np.isnan(yte).any():
        raise ValueError("NaNs found in target values. Check dataset/target_col.")

    if not return_meta:
        return Xtr, ytr, Xte, yte

    # --- meta: what exactly is in each split
    idx_tr = df.index[tr_mask].to_numpy()
    idx_te = df.index[te_mask].to_numpy()
    scen_tr = scen_str[tr_mask].to_numpy()
    scen_te = scen_str[te_mask].to_numpy()
    bench_tr = df["bench"].astype(str)[tr_mask].to_numpy() if "bench" in df.columns else None
    bench_te = df["bench"].astype(str)[te_mask].to_numpy() if "bench" in df.columns else None

    meta: Dict[str, Any] = {
        "train_scenarios": sorted(map(str, tr_set)),
        "test_scenarios":  sorted(map(str, te_set)),
        "feature_cols": feature_cols,
        "train_index": idx_tr,
        "test_index": idx_te,
        "train_groups": {"scenario": scen_tr, "bench": bench_tr},
        "test_groups":  {"scenario": scen_te, "bench": bench_te},
    }
    return Xtr, ytr, Xte, yte, meta


# ------------------------- Example usage (synthetic) -------------------------
if __name__ == "__main__":
    np.random.seed(7)

    def _smooth(x, k=9):
        k = max(3, int(k) | 1)
        w = np.hanning(k); w /= w.sum()
        return np.convolve(x, w, mode="same")

    def make_bench(L=512, events=("mem_access","cond_br_exec","l2d_cache_refill")):
        solo = {ev: _smooth(10 + 2*np.random.rand(L)) for ev in events}
        solo_df = pd.DataFrame(solo)
        def make_scen(scale_dict, noise=0.02):
            d = {}
            for ev in events:
                s = solo_df[ev].values
                d[ev] = s * (1.0 + scale_dict.get(ev, 0.0)) * (1.0 + noise*np.random.randn(len(s)))
            return pd.DataFrame(d)
        scen = {
            "solo": solo_df,
            "interf":           make_scen({"mem_access": 0.05, "cond_br_exec": 0.02}),
            "interf_cc_2_6":    make_scen({"mem_access": 0.12, "l2d_cache_refill": 0.20}),
            "interf_cc_3_5":    make_scen({"cond_br_exec": 0.18}),
            "interf_cc_4_4":    make_scen({"mem_access": 0.25, "l2d_cache_refill": 0.10}),
            "interf_cc_5_3":    make_scen({"mem_access": 0.08, "cond_br_exec": 0.05, "l2d_cache_refill": 0.03}),
            "interf_cc_6_2":    make_scen({"l2d_cache_refill": 0.22}),
        }
        return scen

    def make_configs():
        base = {"cpu_count": 1, "sample_period": 100}
        return {
            "solo":              {**base, "cc_interf": None, "cc_solo": None, "other_vm": "solo", "vm_number":1},
            "interf":            {**base, "cc_interf": None, "cc_solo": None, "other_vm": "interf-1MB", "vm_number":2},
            "interf_cc_2_6":     {**base, "cc_interf": 2, "cc_solo": 6, "other_vm": "interf_cc_2_6-1MB", "vm_number":2},
            "interf_cc_3_5":     {**base, "cc_interf": 3, "cc_solo": 5, "other_vm": "interf_cc_3_5-1MB", "vm_number":2},
            "interf_cc_4_4":     {**base, "cc_interf": 4, "cc_solo": 4, "other_vm": "interf_cc_4_4-1MB", "vm_number":2},
            "interf_cc_5_3":     {**base, "cc_interf": 5, "cc_solo": 3, "other_vm": "interf_cc_5_3-1MB", "vm_number":2},
            "interf_cc_6_2":     {**base, "cc_interf": 6, "cc_solo": 2, "other_vm": "interf_cc_6_2-1MB", "vm_number":2},
        }

    pm_data = {
        "susanc": make_bench(L=384),
        "qsort":  make_bench(L=420),
    }
    pm_cfg = {"susanc": make_configs(), "qsort": make_configs()}
    pm_expected_performance = {
        "susanc": {"interf": 2.22, "interf_cc_2_6": 2.55, "interf_cc_3_5": 2.25,
                   "interf_cc_4_4": 1.80, "interf_cc_5_3": 1.95, "interf_cc_6_2": 1.97, "solo": 1},
        "qsort":  {"interf": 1.70, "interf_cc_2_6": 2.15, "interf_cc_3_5": 1.90,
                   "interf_cc_4_4": 1.50, "interf_cc_5_3": 1.58, "interf_cc_6_2": 1.61, "solo": 1},
    }

    print("Stage 1: Synthetic PMU data created")

    # Event-level pipeline (unchanged)
    dc = DatasetCreator(pm_data, pm_cfg, pm_expected_performance,
                        target="delta", w_short=5, w_long=25, eps=1e-9, training=True)

    dfev = dc.create_dataset_event("susanc", "interf_cc_4_4", "mem_access")
    print("Stage 2: Single (bench,scenario,event) dataset built")
    print(dfev.head(3))

    ds_bench = dc.create_dataset_benchmark("susanc")
    print(f"Stage 3: Event-level (susanc) scenarios: {list(ds_bench.keys())[:5]}")

    # Validation bugfix demonstration
    m = dc.validate_event("susanc", "interf_cc_4_4", "mem_access")
    print("Stage 4: Validation metrics ->", m)

    # -------- NEW: Scenario-level dataset (regression) --------
    scen_reg_df = dc.overall_scenario_level_dataset(label_type="regression")
    print("Stage 5: Scenario-level regression dataset shape:", scen_reg_df.shape)
    print(scen_reg_df[["bench","scenario","y_target"]].head())

    # -------- NEW: Scenario-level dataset (classification) ----
    thresholds = [1.00, 1.10, 1.25, 1.50, np.inf]  # tune for your distributions
    scen_cls_df = dc.overall_scenario_level_dataset(label_type="classification",
                                                    class_thresholds=thresholds)
    print("Stage 6: Scenario-level classification dataset shape:", scen_cls_df.shape)
    print(scen_cls_df[["bench","scenario","y_target"]].head())

    print("Stage 7: Full event-level dataset (flattened)")
    train_df = dc.prepare_data_for_training(dc.overall_dataset())
    Xtr, ytr, Xte, yte, meta = dataset_inp2out(
                                            train_df, target_col="vm_data",
                                            train_scenarios=["interf", "interf_cc_4_4", "interf_cc_5_3"],
                                            test_scenarios=["interf_cc_2_6", "interf_cc_3_5", "interf_cc_6_2"]
                                        )
    print("  Event-level train/test shapes:", Xtr.shape, ytr.shape, Xte.shape, yte.shape)
    print("  Sample y:", ytr[:5], yte[:5])

    print("Stage 8: Scenario-level classification dataset to train/test split")
    scen_cls_df = dc.overall_scenario_level_dataset(label_type="regression")
    Xtr, ytr, Xte, yte, meta = dataset_inp2out(
        scen_cls_df, target_col="y_target",
        train_scenarios=["interf", "interf_cc_4_4", "interf_cc_5_3"],
        test_scenarios=["interf_cc_2_6", "interf_cc_3_5", "interf_cc_6_2"]
    )
    print("Train scenarios:", meta["train_scenarios"])
    print("Test  scenarios:", meta["test_scenarios"])
    print("Rows per split:", len(meta["train_index"]), len(meta["test_index"]))
    print("Scenario-level train/test shapes:", Xtr.shape, ytr.shape, Xte.shape, yte.shape)
    print("Sample y:", ytr, yte)
    # If you need a groups vector for GroupKFold by scenario:
    groups_tr = meta["train_groups"]["scenario"]
    groups_te = meta["test_groups"]["scenario"]