#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 10:01:24 2026

@author: darkmage
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

drive_path="<>"

hist_start_year=1979
hist_end_year=2000
#spatial_slice=2
margin_of_days=5
#%%

def fit_quadratic_trend(series):
    s = pd.to_numeric(series, errors="coerce")
    t = np.arange(len(s), dtype=np.float64)
    X = np.column_stack([np.ones_like(t), t, t**2])
    y = s.to_numpy(dtype=np.float64)
    valid = ~np.isnan(y)
    coefs, _, _, _ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
    pred = X @ coefs
    return coefs, pd.Series(pred, index=s.index, name=series.name)

    """
      #series["month"] = series["date"].apply(lambda x: int(str(x)[5:7]))
        series=g.copy()
        series = series.reset_index()
        series["t"] = series["date"].apply(lambda x: int(str(x)[:4])-2004)
        series["t_sq"] = series["t"]**2
        series["constant"]  = 1
        y = np.array(series.drop(["constant","date","t","t_sq"],axis=1))
        X = np.array(series[["constant","t","t_sq"]])
        coefs, _, _, _ = np.linalg.lstsq(X,y, rcond=None)
        pred = (X @ coefs).ravel()
        return coefs, pd.Series(pred, index=series["date"], name=getattr(g, "name", None))  
    """

def prepare_breach_panel(df, date_col="date"):
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    out["year"] = dt.dt.year
    out["month"] = dt.dt.month

    zone_cols = [c for c in df.columns if c != date_col]

    # 1. Remove each ecoregion's long-run mean across the full sample
    region_demeaned = out[zone_cols].sub(out[zone_cols].mean(axis=0), axis=1)

    # 2. Monthly seasonality across ecoregions (1..12)
    month_seasonality = region_demeaned.groupby(out["month"]).mean()

    # 3. Deseasonalized series (removes both region mean and calendar-month cycle)
    month_map = out["month"].map(month_seasonality.mean(axis=1))
    deseasonalized = region_demeaned.sub(month_map, axis=0)

    # 4. Annual mean / year fixed-effect style series per ecoregion
    annual_means = deseasonalized.groupby(out["year"]).mean()

    return {
        "date": dt,
        "zone_cols": zone_cols,
        "region_demeaned": region_demeaned,
        "month_seasonality": month_seasonality,
        "deseasonalized": deseasonalized,
        "annual_means": annual_means,
    }

def plot_mean_trend_with_zone_band(
    fx_dsn_mn,
    title
):
    dates = fx_dsn_mn.index
    zones = fx_dsn_mn.columns

    pred_df = pd.DataFrame(index=dates, columns=zones, dtype=np.float64)
    for z in zones:
        _, pred_df[z] = fit_quadratic_trend(fx_dsn_mn)

    mean_trend = pred_df.mean(axis=1)
    q25_trend = pred_df.quantile(0.25, axis=1)
    q75_trend = pred_df.quantile(0.75, axis=1)
    min_trend = pred_df.min(axis=1)
    max_trend = pred_df.max(axis=1)

    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    # Background etch of all 52 monthly deseasonalized series
    ax.plot(
        dates,
        fx_dsn_mn.to_numpy(),
        color="#9AA5B1",
        alpha=0.18,
        linewidth=0.65,
        zorder=1,
    )

    # Outer min-max envelope across the 52 zone trend lines
    ax.fill_between(
        dates,
        min_trend.to_numpy(),
        max_trend.to_numpy(),
        color="#1B4965",
        alpha=0.10,
        linewidth=0,
        label="Zone trend min–max range",
        zorder=2,
    )

    # Interquartile band (p25-p75) across the 52 zone trend lines
    ax.fill_between(
        dates,
        q25_trend.to_numpy(),
        q75_trend.to_numpy(),
        color="#1B4965",
        alpha=0.25,
        linewidth=0,
        label="Zone trend IQR (p25–p75)",
        zorder=3,
    )

    # Mean quadratic trend across all 52 zones
    ax.plot(
        dates,
        mean_trend.to_numpy(),
        color="#0F2C59",
        linewidth=2.4,
        label="Mean quadratic trend (52 zones)",
        zorder=4,
    )

    ax.axhline(0, color="#444444", linestyle="--", linewidth=0.8, alpha=0.7, zorder=2)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Deseasonalized Breach Share")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    return fig, ax, pred_df

#%%
df_fx=pd.read_csv(drive_path+"/portfolio_components/fixed_vs_moving_highvpd/timeseries_fixed.csv")
df_mv=pd.read_csv(drive_path+"/portfolio_components/fixed_vs_moving_highvpd/timeseries_moving.csv")
fx = prepare_breach_panel(df_fx, date_col="date")
fx_dsn = fx['deseasonalized']
fx_dsn['date']=pd.to_datetime(fx['date'])
fx_dsn = fx_dsn.set_index('date')

fx_dsn_rolling =fx_dsn.copy()
fx_dsn_rolling = fx_dsn_rolling.rolling(100).mean().dropna()
fx_dsn_mn = fx_dsn.copy()
fx_dsn_mn = fx_dsn_mn.resample("ME").mean()

mv = prepare_breach_panel(df_mv, date_col="date")
mv_dsn = mv['deseasonalized']
mv_dsn['date']=pd.to_datetime(mv['date'])
mv_dsn = mv_dsn.set_index('date')

mv_dsn_rolling =mv_dsn.copy()
mv_dsn_rolling = mv_dsn_rolling.rolling(100).mean().dropna()
mv_dsn_mn = mv_dsn.copy()
mv_dsn_mn = mv_dsn_mn.resample("ME").mean()


title=" VPD: Cross-Zone Mean Quadratic Trend and Dispersion Band"
plot_mean_trend_with_zone_band(fx_dsn_mn,title="Fixed"+title)
plot_mean_trend_with_zone_band(mv_dsn_mn,title="Moving"+title)

#%%

thresholds_timeseries=pd.read_csv(drive_path+"/vpd_max/brazil/moving_threshold_window5_delta20/ecoregions_threshold_timeseries.csv")
# Ensure datetime index (or parse date column if needed)
df_ts = thresholds_timeseries.copy()
df_ts["month"] = df_ts["Unnamed: 0"].apply(lambda x: int(x[5:7]))
df_ts["year"]= df_ts["Unnamed: 0"].apply(lambda x: int(x[:4]))
df_ts = df_ts.set_index("Unnamed: 0")
mv_geq_fx_accel =['439', '440', '441', '443', '445', '469', '476', '481', '482', '493',
       '497', '500', '504', '505', '507', '512', '529', '540', '567', '571',
       '575', '576', '578', '584', '585', '586', '587', '588', '589', '592',
       '596']
df_ts = df_ts.sort_values(by=["year","month"])
mn_ts = df_ts.copy()
mn_ts = mn_ts.groupby(["month","year"]).mean().reset_index()
all_regions = df_ts.columns
mv_less_fx_accel = [i for i in all_regions if i not in mv_geq_fx_accel and i != "month" and i != "year"]
import calendar
#%%
def plot_timeseries_of_thresholds(zone_ids,mn_ts,demean,subtitle_txt,regime):
# Compute calendar-month means (1..12) across numeric threshold columns
#num_cols = df_ts.select_dtypes(include="number").columns
    palettes = {
      "mv_gt_fx": {
          "group_label": "Moving > Fixed",
          "band_outer": "#2ca02c",
          "band_iqr": "#2ca02c",
          "median": "#145214",
          "mean": "#66c266",
          "alpha_outer": 0.14,
          "alpha_iqr": 0.30,
      },
      "fx_ge_mv": {
          "group_label": "Fixed ≥ Moving",
          "band_outer": "#1f77b4",
          "band_iqr": "#1f77b4",
          "median": "#0d3b66",
          "mean": "#5fa8d3",
          "alpha_outer": 0.14,
          "alpha_iqr": 0.30,
      },
  }    
    mn_ts = mn_ts.sort_values(by=["month","year"])
    years = mn_ts["year"]
    pal = palettes[regime]
    if demean == False:
        df = mn_ts.copy()
        mn_txt = "Raw Values of "
    # Demeaned thresholds: monthly mean removed from each calendar month
    if demean==True:
        mn_ts = mn_ts.drop("year",axis=1)
        monthly_means = mn_ts[zone_ids+["month"]].groupby("month").transform("mean")
        thresholds_demeaned = mn_ts[zone_ids] - monthly_means
        thresholds_demeaned = thresholds_demeaned
        thresholds_demeaned["month"]=mn_ts["month"]
        thresholds_demeaned["year"]=years
        df =thresholds_demeaned.copy()
        mn_txt = "Demeaned "
    
    month_names = {m: calendar.month_name[m] for m in range(1, 13)}
    figsize, dpi = (15, 11), 300
    fig, axes = plt.subplots(
          nrows=4,
          ncols=3,
          figsize=figsize,
          dpi=dpi,
          sharex=True,
          sharey=True,
      )
    axes_flat = axes.ravel()
    
    
    for m in range(1, 13):
        ax = axes_flat[m - 1]
        sub = df[df["month"] == m].drop(columns=["month"])
        years = sorted(sub["year"].to_list())
        years = [int(i) for i in years]
        sub = sub.set_index("year")
        sub = sub.sort_index()
    
    # Collapse dates within each (year, zone) first so each zone has 1 value per year
    # (use .median() or .mean() within the calendar month each year)
        year_median = sub[zone_ids].median(axis=1)
        year_mean = sub[zone_ids].mean(axis=1)
        
        year_25 = sub[zone_ids].quantile(0.25,axis=1)
        year_75 = sub[zone_ids].quantile(0.75,axis=1)
        year_95 = sub[zone_ids].quantile(0.95,axis=1)
        year_05 = sub[zone_ids].quantile(0.05,axis=1)
        
        # Clean top/right spines and rotate x-ticks so years don't crowd in 3-column panels
        
       # Plot IQR (25th–75th) inside 5th–95th band, and fix invalid marker="-" -> marker="s"
        ax.fill_between(years, year_05, year_95, color=pal["band_outer"],alpha=pal["alpha_outer"], label="5th–95th pct (zones)" if m == 1 else None)
        ax.fill_between(years, year_25, year_75, color=pal["band_iqr"], alpha=pal["alpha_iqr"], label="25th–75th IQR (zones)" if m == 1 else None)
        ax.plot(years, year_median, color=pal["median"], linewidth=1.8, marker="o", markersize=3, label="Median across zones" if m == 1 else None)
        ax.plot(years, year_mean, color=pal["mean"], linewidth=1.8, marker="s", markersize=1.5,alpha=0.5, label="Mean across zones" if m == 1 else None)
        
       # Move layout & show OUTSIDE the month loop; add reference zero-line, title, and legend
        ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(years)
        ax.tick_params(axis="x", rotation=45, labelsize=8)# Clarify units in axis label & add a source caption for credibility
        ax.set_ylabel(f"{mn_txt}Threshold (hPa)")
        ax.set_title(f"{month_names[m]} (1979–2025)", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.005, "Source: Copernicus AgERA5 (1979–2025); monthly calendar 95th percentile threshold per ecoregion.", fontsize=8.5, color="#555555")
    # (after the for-loop ends:)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"{mn_txt}VPD 95th Percentile Thresholds Across Central South American Ecoregions (2005–2025)", fontsize=14, fontweight="bold", y=0.98)
    fig.text(0.5, 0.935, subtitle_txt, ha="center", fontsize=10.5, style="italic", color="#444444")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    plt.show()
#%%
plot_timeseries_of_thresholds(zone_ids=mv_geq_fx_accel, mn_ts=mn_ts, demean=True, subtitle_txt="From scatter (Moving > Fixed): higher explicit Δ² breach-area acceleration under rolling thresholds → non-monotonic thresholds",regime="mv_gt_fx")
plot_timeseries_of_thresholds(zone_ids=mv_less_fx_accel, mn_ts=mn_ts, demean=True, subtitle_txt="From scatter (Fixed ≥ Moving): higher or equal explicit Δ² breach-area acceleration under fixed thresholds → monotonic thresholds",regime="fx_ge_mv")
