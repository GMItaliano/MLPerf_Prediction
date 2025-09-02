def scen_common_events(scene_evs):
    import collections

    if not scene_evs:
        return []

    event_counts = collections.defaultdict(int)
    event_values = collections.defaultdict(list)

    # Count event occurrences and collect their values
    for scenario in scene_evs:
        for event_name, ev_val in scenario.items():
            event_counts[event_name] += 1
            event_values[event_name].append(ev_val)
    
    # Sort events by frequency (most common first)
    sorted_events = sorted(event_counts.items(), key=lambda item: item[1], reverse=True)
    
    # Get the top 12 most frequent events
    top_12_events_names = [event_name for event_name, count in sorted_events[:12]]
    
    top_events_with_avg = []
    for event_name in top_12_events_names:
        # Calculate the highest average value for each of the top events
        highest_avg_val = max(event_values[event_name]) if event_values[event_name] else 0
        top_events_with_avg.append((event_name, highest_avg_val))
        
    return top_events_with_avg

#def dataset_per_ev(pm_data, pm_plat_data):

    

if __name__ == "__main__": # Validation code for scen_common_events
    
    # Example usage with your provided data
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
    qsort_events_data = {
        "bus_access": 1.7395428890627957,
        "bus_access_st": 1.246889952230261,
        "dwr_pipe_stall": 1.1558528674155615,
        "inst_cache_thrott_occ": 1.1369828474367352,
        "l2d_cache_refill": 1.1165414705820675,
        "read_alloc_mode": 1.0908346635791182,
        "l1i_tlb_refill": 0.9701261085257444,
        "l1d_tlb_refill": 0.4815557558904163,
        "non_cache_ext_mem_req": 0.0004276124597046318,
        "bus_cycles": 1.2401109902795053e-07,
        "cpu_cycles": 8.626361924241915e-08
    }
    basicmath_events_data = {
        "l1i_tlb_refill": 1.4176432596626019,
        "l1d_tlb_refill": 1.413074289228197,
        "bus_access_ld": 1.0344467698696354,
        "dwr_pipe_stall": 1.0313700014356342,
        "l2d_cache_refill": 1.028451644450655,
        "bus_access_st": 1.0216802442390918,
        "read_alloc_mode": 1.000571992667181
    }
    events_data = [susanc_events_data, qsort_events_data, basicmath_events_data]

    top_events_with_values = scen_common_events(events_data)
    print("Top 12 most common events with their max values:")
    print(top_events_with_values)
    