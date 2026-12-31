import logging
import os
from datetime import datetime
import pandas as pd
import re

FILENAME_PATTERN = re.compile(
    r'^(?:(?P<vm1>[^_]+_ps_\d+_s_\d+)'  # optional VM spec
    r'_ev_(?P<event_code>0x[0-9A-Fa-f]+-0x[0-9A-Fa-f]+)'
    r'(?:_(?P<interf>interf_[^_]+_[^_]+_[^_]+))?'
    r'_(?P<workload>[^_]+(?:_[^_]+)*)_)?'
    r'(?P<interf_type>(?:interf(?:_cc_(?P<cc_interf>\d+)_(?P<cc_solo>\d+))?|[a-z]+(?:_[A-Za-z0-9-]+)*))_'
    r'(?P<cpu_count>\d+)cpu_'
    r'(?P<monitor_type>pm|bm)_(?:counts|median)\.csv$'
    r'|^(?P<barefile>(interf(?:_cc_(?P<cc_interf_b>\d+)_(?P<cc_solo_b>\d+))?|interf|solo))\.csv$'
)

def parse_filename(fname: str) -> dict:
    fname = os.path.basename(fname)
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    gd = m.groupdict()

    # If it's a minimal file
    if gd.get("barefile"):
        return {
            'interf_type': gd['barefile'],
            'cc_interf': int(gd['cc_interf_b']) if gd.get('cc_interf_b') else None,
            'cc_solo': int(gd['cc_solo_b']) if gd.get('cc_solo_b') else None,
            'cpu_count': None,
            'monitor_type': None,
            'guest1': None,
            'guest2': None,
            'period': None,
            'samples': None,
            'event_code': None,
            'workload': None,
        }

    # Standard case
    result = {
        'guest1': None,
        'period': None,
        'samples': None,
        'event_code': gd.get('event_code'),
        'guest2': None,
        'interf_type': gd.get('interf_type'),
        'workload': gd.get('workload'),
        'monitor_type': gd.get('monitor_type'),
        'cpu_count': int(gd['cpu_count']) if gd.get('cpu_count') else None,
        'cc_interf': int(gd['cc_interf']) if gd.get('cc_interf') else None,
        'cc_solo': int(gd['cc_solo']) if gd.get('cc_solo') else None,
    }

    if gd.get("vm1"):
        vm1 = gd['vm1']
        guest1, rest = vm1.split('_ps_')
        period, samples = rest.split('_s_')
        result.update({
            'guest1': guest1,
            'period': period,
            'samples': samples,
        })

    if gd.get("interf"):
        segs = gd['interf'].split('_', 3)
        result['guest2'] = segs[1]

    return result

def get_common_events_across_scenarios(pm_data):
    # Start with the set of events from the first scenario
    common_cols = set(next(iter(pm_data.values())).columns)

    # Intersect with the events of each other scenario
    for df in pm_data.values():
        common_cols &= set(df.columns)

    return sorted(common_cols)

def collect_org_dir(org_dir):
    pm_data = {}
    pm_data_scaled = {}
    pm_data_plat_config = {}

    pm_data_common = {}
    pm_data_scaled_common = {}

    if not os.path.isdir(org_dir):
        raise ValueError(f"{org_dir} is not a valid directory.")
    
    for f in os.listdir(org_dir):
        fpath = os.path.join(org_dir, f)
        if not f.endswith(".csv"):
            continue
        else:
            meta_ib = parse_filename(f)
            itype = meta_ib.get("interf_type") or meta_ib.get("bare") or "solo"
            mtype = meta_ib.get("monitor_type") or "pm"
            if mtype == "pm":
                df = pd.read_csv(fpath)
                unnamed_cols = [col for col in df.columns if col.startswith('Unnamed')]
                if unnamed_cols:
                    df.drop(columns=unnamed_cols, inplace=True)
                if itype not in pm_data:
                    pm_data[itype] = df.copy()
                    pm_data_plat_config[itype] = {
                        'cpu_count': meta_ib.get('cpu_count', None) or 1,
                        'cc_interf': meta_ib.get('cc_interf', None),
                        'cc_solo': meta_ib.get('cc_solo', None),
                        'vm_number': 1 if itype == 'solo' else 2,
                        'other_vm': f"{itype}-1MB" if itype != 'solo' else 'solo',
                        'sample_period': meta_ib.get('period', None) or 100, # Default to 100us if not specified
                    }
                    # print len of df columns
                    print(f"[INFO] Loaded {f} with shape {df.shape}")
            else:
                print(f"[WARN] Skipping {f}")

    common_evs = get_common_events_across_scenarios(pm_data)

    pm_data_common = {
        scenario: df[common_evs] for scenario, df in pm_data.items()
    }
    pm_data_common_sorted = dict(sorted(pm_data_common.items(), key=lambda x: x[0]))

    return pm_data_common_sorted, pm_data_plat_config

def only_specific_events(pm_data, specific_events):
    if not specific_events:
        return pm_data

    filtered_data = {}
    for scenario, df in pm_data.items():
        filtered_cols = [col for col in df.columns if col in specific_events]
        missing = sorted(set(specific_events) - set(df.columns))
        if not filtered_cols:
            raise ValueError(f"No configured events found in scenario {scenario!r}")
        if missing:
            logging.warning("Scenario %s is missing configured events: %s", scenario, missing)
        filtered_data[scenario] = df[filtered_cols]

    return filtered_data

def extend_with_lags(data):

    max_lag = 0
    for scen in data.items:
        max_lag = max(max_lag, max(data[scen].shape[0], 1))

    for scen, df in data.items():
        ext_data = df[-1]
        for col in df.columns:
            for lag in range(1, max_lag + 1):
                ext_data[col] = df[col].shift(lag)

###############################################################
############## Main function to transform data ################
###############################################################
def data_transform(path, specific_events=None):
    pm_data, pm_data_plat_config = collect_org_dir(path)
    if specific_events:
        pm_data = only_specific_events(pm_data, specific_events)

    
    return pm_data, pm_data_plat_config

if __name__ == "__main__":
    # Example usage
    data_dir = "/home/goncalo/ML-perf/storage/diogo_values/clean_susanc_small"

    susanc_events_data = {
        "cond_br_exec": 1.8690231479965893,
        "pc_write_retired": 1.8251751117361739,
        "read_alloc_mode": 1.6844453840365237,
        "br_mis_pred": 1.4385828490806964,
        "dwr_pipe_stall": 1.393394060069328,
        "l1i_cache_refill": 1.29442607831225,
        "l1d_cache_wb": 1.1816515133291718,
        "mem_access": 1.1651823007666815,
        "l2d_cache_refill": 0.8530554377127981,
        "l2d_cache_wb": 0.3804023834147726,
        "unaligned_ldst_retired": 0.11913813747148509,
        "l1i_tlb_refill": 0.043877598208019813,
    }

    data, config = data_transform(data_dir, specific_events=susanc_events_data)
    for scenario, df in data.items():
        print(f"Scenario: {scenario}, Data shape: {df.shape}")
        print(df.head())
    print("Platform Configurations:")
    for scenario, cfg in config.items():
        print(f"Scenario: {scenario}, Config: {cfg}")