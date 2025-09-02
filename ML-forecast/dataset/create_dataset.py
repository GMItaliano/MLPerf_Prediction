import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List

class DatasetCreator:
    """
    pm_data:        {bench -> {scenario -> DataFrame}} or {scenario -> DataFrame} (auto-wrapped)
    pm_data_config: {bench -> {scenario -> cfg_dict}}   or {scenario -> cfg_dict} (auto-wrapped)

    target: "delta"  -> expected_ev_data = (scenario - solo) / (solo + eps)
            "absolute" -> expected_ev_data = scenario
    """

    def __init__(self, pm_data, pm_data_config, target: str = "delta",
                 w_short: int = 5, w_long: int = 25, eps: float = 1e-9, training=True):
        self.training = training
        if training:
            assert target in ("delta", "absolute")
            self.target = target
        self.pm_data = self._normalize(pm_data)
        self.pm_cfg  = self._normalize(pm_data_config)
        self.wS, self.wL = w_short, w_long
        self.eps = eps
        self.bench_id = {}

    # ---------- hierarchy: event -> scenario -> benchmark -> overall ----------

    def create_dataset_event(self, bench: str, scenario: str, event: str) -> Optional[pd.DataFrame]:
        """Lowest level: build a DataFrame for one (bench, scenario, event)."""
        scen_map = self.pm_data.get(bench, {})
        solo_df  = self._num_df(scen_map.get("solo"))
        scen_df  = self._num_df(scen_map.get(scenario))
        # if solo_df is None or scen_df is None or event not in solo_df.columns or event not in scen_df.columns:
        #     return None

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

        # scenario values (ground truth)
        scen_vals = scen_df[event].to_numpy()[:L]

        # target
        if self.training:
            if self.target == "absolute":
                y = scen_vals
            else:  # delta
                y = (scen_vals - solo_ev) / (solo_ev + self.eps)
        else:
            y = np.full(L, np.nan)

        # config columns (expanded)
        cfg_raw = (self.pm_cfg.get(bench, {}) or {}).get(scenario, {})
        cfg_cols = self._cfg_to_cols(cfg_raw)

        df_out = pd.DataFrame({
            "t": np.arange(L, dtype=int),
            # inputs (what SVR will "read")
            "ev_data": solo_ev,        # alias for clarity; same as solo_ev
            "solo_ev": solo_ev,
            "solo_ev_d1": solo_d1,
            f"solo_ev_r{self.wS}": solo_rS,
            f"solo_ev_r{self.wL}": solo_rL,
            "bench_id": self.bench_id[bench],
            # target (what SVR will fit to)
            "expected_ev_data": y,
        })

        if not self.training:
            del df_out["expected_ev_data"]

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
        # intersect events to ensure availability in both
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
            # if scenario == "solo":
            #     continue
            ds_scen = self.create_dataset_scenario(bench, scenario)
            if ds_scen:
                out[scenario] = ds_scen
        return out

    def overall_dataset(self) -> Dict[str, Dict[str, Dict[str, pd.DataFrame]]]:
        """Top level: all benches."""
        return {bench: self.create_dataset_benchmark(bench) for bench in self.pm_data.keys()}

    # ---------- utilities ----------

    def prepare_data_for_training(self, nested) -> pd.DataFrame:
        """Flatten nested dict into a tidy table with (bench, scenario, event, t, features, expected_ev_data)."""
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
        """Preview columns as requested."""
        shown = 0
        for bench, scen_map in (nested or {}).items():
            for scenario, ev_map in (scen_map or {}).items():
                for ev, df in (ev_map or {}).items():
                    print(f"[{bench}]/{scenario}/{ev} -> {list(df.columns)}")
                    shown += 1
                    if shown >= max_items:
                        return

    # ---------- simple validation ----------

    def validate_event(self, bench: str, scenario: str, event: str) -> Optional[Dict[str, float]]:
        """
        Simple internal check that dataset rows align and that 'expected_ev_data' is consistent with (solo, scenario).
        Returns metrics: length, mae_recon (should be ~0), zero_rate_solo.
        """
        dfev = self.create_dataset_event(bench, scenario, event)
        if dfev is None or dfev.empty:
            return None

        # get original scenario series and solo
        scen_df = self._num_df(self.pm_data[bench][scenario])
        solo_df = self._num_df(self.pm_data[bench]["solo"])
        L = min(len(scen_df), len(solo_df))
        scen_vals = scen_df[event].to_numpy()[:L]
        solo_vals = solo_df[event].to_numpy()[:L]

        # reconstruct from dataset target
        y = dfev["expected_ev_data"].to_numpy()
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
        # Heuristic: if values are DataFrames or dicts of configs (scenarios), leave nested; else wrap.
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

if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    np.random.seed(7)

    # --------- fabricate synthetic PMU data (two benches) ---------
    def _smooth(x, k=9):
        k = max(3, int(k) | 1)
        w = np.hanning(k); w /= w.sum()
        return np.convolve(x, w, mode="same")

    def make_bench(L=512, events=("mem_access","cond_br_exec","l2d_cache_refill")):
        # strictly positive solo to keep delta well-conditioned
        solo = {ev: _smooth(10 + 2*np.random.rand(L)) for ev in events}
        solo_df = pd.DataFrame(solo)

        def make_scen(scale_dict, noise=0.02):
            d = {}
            for ev in events:
                s = solo_df[ev].values
                d[ev] = s * (1.0 + scale_dict.get(ev, 0.0)) * (1.0 + noise*np.random.randn(len(s)))
            return pd.DataFrame(d)

        # scenario effects (per-event scaling)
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
        cfg = {
            "solo":              {**base, "cc_interf": None, "cc_solo": None, "other_vm": "solo", "vm_number":1},
            "interf":            {**base, "cc_interf": None, "cc_solo": None, "other_vm": "interf-1MB", "vm_number":2},
            "interf_cc_2_6":     {**base, "cc_interf": 2, "cc_solo": 6, "other_vm": "interf_cc_2_6-1MB", "vm_number":2},
            "interf_cc_3_5":     {**base, "cc_interf": 3, "cc_solo": 5, "other_vm": "interf_cc_3_5-1MB", "vm_number":2},
            "interf_cc_4_4":     {**base, "cc_interf": 4, "cc_solo": 4, "other_vm": "interf_cc_4_4-1MB", "vm_number":2},
            "interf_cc_5_3":     {**base, "cc_interf": 5, "cc_solo": 3, "other_vm": "interf_cc_5_3-1MB", "vm_number":2},
            "interf_cc_6_2":     {**base, "cc_interf": 6, "cc_solo": 2, "other_vm": "interf_cc_6_2-1MB", "vm_number":2},
        }
        return cfg

    pm_data = {
        "susanc": make_bench(L=384),
        "qsort":  make_bench(L=420),
    }
    pm_cfg = {
        "susanc": make_configs(),
        "qsort":  make_configs(),
    }

    print("Stage 1: Synthetic PMU data created")

    # --------- build datasets with your DatasetCreator (delta target) ---------
    # NOTE: Target='delta' is safe here because solo is strictly >0 in our synthetic data.
    dc = DatasetCreator(pm_data, pm_cfg, target="delta", w_short=5, w_long=25, eps=1e-9)

    # Lowest level: one event from one scenario
    dfev = dc.create_dataset_event("susanc", "interf_cc_4_4", "mem_access")
    print("Stage 2: Single (bench,scenario,event) dataset built")
    print(dfev.head(3))

    # Middle: all events for one scenario
    ds_scen = dc.create_dataset_scenario("susanc", "interf_cc_4_4")
    print(f"Stage 3: Scenario dataset has {len(ds_scen)} events")

    # Higher: all scenarios/events for one benchmark
    ds_bench = dc.create_dataset_benchmark("susanc")
    print(f"Stage 4: Benchmark dataset (susanc) has {len(ds_bench)} scenarios")

    # Top: all benches
    ds_all = dc.overall_dataset()
    print(f"Stage 5: Overall dataset has {len(ds_all)} benches")

    # Preview schemas as requested
    dc.print_schema(ds_all, max_items=6)

    # --------- simple internal validation ---------
    # Validate exact reconstruction from (solo, expected) for a few pairs
    pairs = [
        ("susanc", "interf_cc_4_4", "mem_access"),
        ("susanc", "interf_cc_3_5", "cond_br_exec"),
        ("qsort",  "interf_cc_2_6", "l2d_cache_refill"),
    ]
    print("Stage 6: Validation metrics")
    for bench, scenario, event in pairs:
        m = dc.validate_event(bench, scenario, event)
        print(f"{bench}/{scenario}/{event} -> {m}")

    # --------- flatten to a tidy training table (optional check) ---------
    train_df = dc.prepare_data_for_training(ds_all)
    print("Stage 7: Tidy table shape:", train_df.shape)
    print("Columns (first 12):", list(train_df.columns)[:12])
    print(train_df.groupby(["bench","scenario","event"]).size().head())
    print("Done.")
