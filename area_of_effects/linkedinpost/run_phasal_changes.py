import phasal_changes

phasal_changes=fixed_vs_rolling(metric_str=metric_str, 
                                hist_start_year=1979, 
                                hist_end_year=2000, present_start_year=2005, 
                                present_end_year=2025, margin_of_days=5,
                                fixed_path_flag=f"{drive_path}/{metric_str}/brazil/masked_fixed_breaches/")
phasal_changes.merge_the_slices(breach_type="upper", percentile=95)
phasal_changes.plot_fixed_phasal_changes(title_str="Extreme VPD (95th Perc.) Breach Events in Central South America (2005-2025)",subtitle_flag="1979-2000")
phasal_changes.plot_moving_phasal_changes(title_str="Extreme VPD (95th Perc.) Breach Events in Central South America (2005-2025)",subtitle_flag="Moving 20years, gap length=5")
