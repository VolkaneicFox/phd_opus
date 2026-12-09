#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 13:33:33 2026

@author: darkmage
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import geopandas as gpd
from matplotlib.gridspec import GridSpec
drive_path=""

hist_start_year=1979
hist_end_year=2000
#spatial_slice=2
margin_of_days=5
shapefile_path = f"{drive_path}/eco_regions_centralSA/SA_Ecoregions_Clipped.shp"
eco_zones = gpd.read_file(shapefile_path, encoding="ISO-8859-1")
eco_zones = eco_zones[["geometry", "ECO_NAME", "ECO_ID"]].set_index("ECO_ID")
eco_names = eco_zones[["ECO_NAME"]].to_dict()["ECO_NAME"]

#%%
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

def find_alpha_beta_gamma(series):
    s = pd.to_numeric(series, errors="coerce")
    t = np.arange(len(s), dtype=np.float64)
    X = np.column_stack([np.ones_like(t), t, t**2])
    y = s.to_numpy(dtype=np.float64)
    valid = ~np.isnan(y)
    coefs, _, _, _ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
    pred = X @ coefs
    return coefs, pd.Series(pred, index=s.index, name=series.name)

def return_acceleration(indf):
    df = indf.copy()
    #df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df.set_index("date").resample("ME").mean().reset_index()
    
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    
    df = df.sort_values(by=["month","year"])
    df = df.set_index("date")
    speed = df.groupby("month").transform("diff")
    speed = speed.reset_index().dropna().drop("year",axis=1)
    speed["month"]= speed["date"].dt.month
    speed["year"]=speed["date"].dt.year
    speed = speed.sort_values(by = ["month","year"])
    speed = speed.set_index("date").drop("year",axis=1)
    accel = speed.groupby("month").transform("diff")
    accel = accel.reset_index()
    accel["month"] = accel["date"].dt.month
    accel_month = accel.copy().set_index("date")
    accel_median_month = accel_month.groupby("month").median()
    accel_median = accel_median_month.median(axis=0)
    
    accel_month = accel.copy().set_index("date")
    accel_mean_month = accel_month.groupby("month").mean()
    accel_mean = accel_mean_month.mean(axis=0)
    
    return accel,accel_mean,accel_median,accel_mean_month,accel_median_month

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

zones = fx_dsn_mn.columns
fx_coefs={}
fx_preds={}
for z in zones:
    fx_coefs[z],fx_preds[z]=find_alpha_beta_gamma(fx_dsn_mn[z])

fx_accel,fx_accel_mean, fx_accel_median, fx_accel_mean_month, fx_accel_median_month = return_acceleration(df_fx)
mv = prepare_breach_panel(df_mv, date_col="date")
mv_dsn = mv['deseasonalized']
mv_dsn['date']=pd.to_datetime(mv['date'])
mv_dsn = mv_dsn.set_index('date')

mv_dsn_rolling =mv_dsn.copy()
mv_dsn_rolling = mv_dsn_rolling.rolling(100).mean().dropna()
mv_dsn_mn = mv_dsn.copy()
mv_dsn_mn = mv_dsn_mn.resample("ME").mean()

mv_coefs={}
mv_preds={}
for z in zones:
    mv_coefs[z],mv_preds[z]=find_alpha_beta_gamma(mv_dsn_mn[z])

mv_accel,mv_accel_mean, mv_accel_median, mv_accel_mean_month, mv_accel_median_month = return_acceleration(df_mv)
fxcoefs_df = pd.DataFrame(columns = ["alpha","beta","gamma"])
fxpreds_df = []
mvcoefs_df = pd.DataFrame(columns = ["alpha","beta","gamma"])
mvpreds_df = []
for  z in zones:
    fxcoefs_df.loc[z] = fx_coefs[z]
    fxpreds_df.append(fx_preds[z])
    mvcoefs_df.loc[z] = mv_coefs[z]
    mvpreds_df.append(mv_preds[z])
fxpreds_df=pd.concat(fxpreds_df,axis=1)
mvpreds_df=pd.concat(mvpreds_df,axis=1)

#%%

def make_the_plots(df):
    """
    we want to scatter the fx_gamma vs mv_gamma, 
    fx_accel_median/mean vs mv_accel_median/mean
    we want the histograms of:
        fx_accel_mean_month, fx_accel_median_month
        mv_accel_mean_month, mv_accel_median_month
    """

#%%

def _plot_single_panel(
    ax,
    flag,
    fx_series: pd.Series,
    mv_series: pd.Series,
    title: str,
    xlabel: str = "fixed history",
    ylabel: str = "moving history",
    top_k: int = 10,
    eco_names=eco_names,
) -> pd.DataFrame:
  df = pd.DataFrame({
      "fixed": pd.to_numeric(fx_series, errors="coerce"),
      "moving": pd.to_numeric(mv_series, errors="coerce"),
  }).dropna()

  # Rank zones jointly on fixed and moving (z-score sum so scale doesn't dominate)
  f_std = df["fixed"].std(ddof=0)
  m_std = df["moving"].std(ddof=0)
  z_fixed = (df["fixed"] - df["fixed"].mean()) / f_std if f_std > 0 else 0.0
  z_moving = (
      (df["moving"] - df["moving"].mean()) / m_std if m_std > 0 else 0.0
  )
  df["joint_rank_score"] = z_fixed + z_moving

  both_pos = df[(df["fixed"] > 0) & (df["moving"] > 0)].sort_values(
      "joint_rank_score", ascending=False
  )
  mv_geq_fx = df[df["moving"] >= df["fixed"]]
  if len(both_pos) >= top_k:
    top10 = both_pos.head(top_k)
  else:
    fallback = df.drop(index=both_pos.index).sort_values(
        "joint_rank_score", ascending=False
    )
    top10 = pd.concat([both_pos, fallback.head(top_k - len(both_pos))])

  # Regime color rule across ALL zones
  is_mv_gt_fx = df["moving"] > df["fixed"]
  mv_gt = df[is_mv_gt_fx]
  fx_ge_mv = df[~is_mv_gt_fx]

  top10_idx = top10.index
  mv_gt_rest = mv_gt.drop(index=top10_idx, errors="ignore")
  fx_ge_mv_rest = fx_ge_mv.drop(index=top10_idx, errors="ignore")
  top10_mv_gt = top10[top10["moving"] > top10["fixed"]]
  top10_fx_ge_mv = top10[~(top10["moving"] > top10["fixed"])]

  corr_val = df[["fixed", "moving"]].corr(method="spearman").values[0, 1]
  corr_val = np.round(corr_val, 2)

  # Non-top-k zones: green for moving > fixed, blue for fixed >= moving
  ax.scatter(
      mv_gt_rest["fixed"],
      mv_gt_rest["moving"],
      color="#2ca02c",
      alpha=0.65,
      s=42,
      zorder=3,
      label=f"Moving > Fixed ({len(mv_gt)})",
  )
  ax.scatter(
      fx_ge_mv_rest["fixed"],
      fx_ge_mv_rest["moving"],
      color="#1f77b4",
      alpha=0.65,
      s=42,
      zorder=3,
      label=f"Fixed ≥ Moving ({len(fx_ge_mv)})",
  )

  # Top-k zones: same green/blue encoding, emphasized with dark edge + larger marker
  if len(top10_mv_gt) > 0:
    ax.scatter(
        top10_mv_gt["fixed"],
        top10_mv_gt["moving"],
        color="#2ca02c",
        edgecolor="#111111",
        linewidth=1.1,
        alpha=0.95,
        s=80,
        zorder=5
    )
  if len(top10_fx_ge_mv) > 0:
    ax.scatter(
        top10_fx_ge_mv["fixed"],
        top10_fx_ge_mv["moving"],
        color="#1f77b4",
        edgecolor="#111111",
        linewidth=1.1,
        alpha=0.95,
        s=80,
        zorder=5
    )

  ax.axhline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
  ax.axvline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)

  all_vals = np.concatenate([df["fixed"].to_numpy(), df["moving"].to_numpy()])
  low, high = np.nanmin(all_vals), np.nanmax(all_vals)
  pad = 0.08 * (high - low) if high > low else 0.01
  line_min, line_max = low - pad, high + pad
  ax.plot(
      [line_min, line_max],
      [line_min, line_max],
      color="#444444",
      linestyle="--",
      linewidth=1.3,
      alpha=0.85,
      zorder=4,
      label="45° line (y = x)",
  )

  if flag == "accel":
    print("The top 10 for accel: ")
  elif flag == "gamma":
    print("The top 10 for gamma: ")

  for zone_id, row in top10.iterrows():
    label = eco_names[int(zone_id)]
    print(zone_id, " : ", label)
    text_color = "#1b5e20" if row["moving"] > row["fixed"] else "#0d47a1"
    ax.annotate(
        label,
        (row["fixed"], row["moving"]),
        textcoords="offset points",
        xytext=(5, 4),
        fontsize=8,
        fontweight="bold",
        color=text_color,
        zorder=6,
    )

  ax.text(
      0.04,
      0.95,
      f"Spearman ρ = {corr_val:.2f}",
      transform=ax.transAxes,
      ha="left",
      va="top",
      fontsize=8.5,
      fontweight="bold",
      color="#222222",
      bbox=dict(
          boxstyle="round,pad=0.3",
          facecolor="#ffffff",
          edgecolor="#cccccc",
          alpha=0.88,
      ),
      zorder=7,
  )

  ax.set_xlabel(xlabel)
  ax.set_ylabel(ylabel)
  ax.set_title(title)
  ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
  ax.grid(True, linestyle=":", alpha=0.5)
  return top10, mv_geq_fx

def plot_accel_and_gamma_side_by_side(
    fx_accel: pd.Series,
    mv_accel: pd.Series,
    fx_gamma: pd.Series,
    mv_gamma: pd.Series,
    top_k: int = 10,
    eco_names=eco_names,
):
  fig = plt.figure(figsize=(18, 9.2), dpi=150)
  # Reserve a dedicated bottom row for the caption box
  gs = GridSpec(
      nrows=2,
      ncols=2,
      height_ratios=[10, 1.8],
      hspace=0.28,
      wspace=0.22,
      figure=fig,
  )

  ax_accel = fig.add_subplot(gs[0, 0])
  ax_gamma = fig.add_subplot(gs[0, 1])
  ax_cap = fig.add_subplot(gs[1, :])

  top10_accel, mv_geq_fx_accel = _plot_single_panel(
      ax=ax_accel,
      fx_series=fx_accel,
      mv_series=mv_accel,
      title="Panel-a) Explicit Acceleration: Within-Month Double Difference",
      top_k=top_k,
      eco_names=eco_names,
      flag="accel",
      xlabel="Fixed Baseline (Δ² Breach Share)",
      ylabel="Moving Baseline (Δ² Breach Share)"
  )

  top10_gamma, mv_geq_fx_gamma = _plot_single_panel(
      ax=ax_gamma,
      fx_series=fx_gamma,
      mv_series=mv_gamma,
      title="Panel-b) Smooth Acceleration: Quadratic Curvature (γ)",
      top_k=top_k,
      eco_names=eco_names,
      flag="gamma",
      xlabel="Fixed Baseline Curvature (γ)",
      ylabel="Moving Baseline Curvature (γ)"
  )

  # Dedicated caption box across the full width at the bottom
  ax_cap.axis("off")

  # Subtle left accent bar (matches your top-10 red markers) for publication polish
  ax_cap.plot(
      [0.005, 0.005],
      [0.12, 0.90],
      transform=ax_cap.transAxes,
      color="#990000",
      linewidth=3.0,
      solid_capstyle="butt",
      clip_on=False,
  )

  # Clean multi-line caption with mathtext bolding and Unicode symbols
  formatted_caption = (
      r"$\mathbf{Fixed\ vs.\ moving\ VPD\ baselines\ across\ 52\ ecoregions\ (spatial\ share\ of\ daily\ breaches).}$"
      "\n"
      r"$\mathbf{Left\ (Panel\ a):}$ Median within-month year-on-year double differences (Δ²), preserving sharp interannual swings (e.g., wet-to-dry flips)."
      "\n"
      r"$\mathbf{Right\ (Panel\ b):}$ Quadratic time-trend curvature (γ), capturing smooth long-run bending." "\n"
      r"$\mathbf{Markers:}$ The top 10 jointly accelerating eco-regions are named; dashed blue marks $y = x$."
  )

  ax_cap.text(
      0.016,
      0.88,
      formatted_caption,
      transform=ax_cap.transAxes,
      va="top",
      ha="left",
      fontsize=9.5,
      linespacing=1.45,
      color="#222222",
      bbox=dict(
          boxstyle="round,pad=0.65,rounding_size=0.15",
          facecolor="#f8f9fa",
          edgecolor="#dcdcdc",
          linewidth=0.9,
      ),
  )
  # 1. Main Title (Bold, dark charcoal, clear visual anchor)
  fig.suptitle(
      "Playing Catch-Up: Recalibrating Atmospheric Dryness Risk Beyond a 1979–2000 Baseline",
      fontsize=14.5,
      fontweight="bold",
      color="#111111",
      y=0.965,
  )

  fig.text(
      0.5,
      0.922,
      "1979–2000 fixed benchmark vs. annually updating thresholds  |  Within-month double differences (Panel a) vs. Quadratic curvature γ (Panel b)",
      ha="center",
      va="top",
      fontsize=10.5,
      color="#444444",
  )
  gs.update(top=0.84, bottom=0.06, left=0.07, right=0.97)

  return fig, top10_accel, top10_gamma, mv_geq_fx_accel, mv_geq_fx_gamma


# Example call:
fig, top10_accel, top10_gamma, mv_geq_fx_accel, mv_geq_fx_gamma = plot_accel_and_gamma_side_by_side(
    fx_accel=fx_accel_median,
    mv_accel=mv_accel_median,
    fx_gamma=fxcoefs_df["gamma"],
    mv_gamma=mvcoefs_df["gamma"],
    top_k=10,
    eco_names=eco_names,
)
plt.show()





#%% plot three panels of the ecoregion maps with the accels and gammas of fixed and moving

def return_integer_indices(list_of_dfs, list_of_cols):
    outlist = []
    c = 0
    for df in list_of_dfs:
        df = df.sort_index()
        df = df.reset_index()
        df["index"] = df["index"].astype(int)
        df.columns = ["ECO_ID", list_of_cols[c]]
        df = df.set_index("ECO_ID")
        c=c+1
        outlist.append(df)
        
    return pd.concat(outlist,axis=1)
        
list_of_cols = ["Fix. Hist. Sec. Diff (median)","Mov. Hist. Sec. Diff (median)",
                "Fix. Hist. Quad. Curve","Mov. Hist. Quad. Curve"]
regional_accelerations = return_integer_indices([fx_accel_median,mv_accel_median,
                                                 fxcoefs_df["gamma"],mvcoefs_df["gamma"]],
                                                list_of_cols=list_of_cols)

regional_accelerations_zones = pd.concat([eco_zones,regional_accelerations],axis=1)

regional_accelerations_zones.to_file(f"{drive_path}/portfolio_components/fixed_vs_moving_highvpd/regional_accelerations_geo.shp")

#%%

regional_accelerations_zones=gpd.read_file(f"{drive_path}/portfolio_components/fixed_vs_moving_highvpd/regional_accelerations_geo.shp")
"""
has columns: ['ECO_ID', 'ECO_NAME', 'Fix. Hist.', 'Mov. Hist.', 'Fix. His_1',
       'Mov. His_1', 'geometry']
_1 indicates the Quad. Curve
"""
from matplotlib.lines import Line2D
gdf = regional_accelerations_zones.copy().to_crs(epsg=4326) 
#%%
gdf= gdf.drop("Fix. His_1",axis=1)
#%%
list_of_cols = {"Fix. Hist.":"Fix. Hist. Sec. Diff (median)",
                "Mov. Hist.":"Mov. Hist. Sec. Diff (median)",
                "Mov. His_1":"Mov. Hist. Quad. Curve"}
cmap = "Reds"
TROPIC_OF_CAPRICORN = -23.4362
plot_cols = list(list_of_cols.keys())
fig, axes = plt.subplots(
    nrows=1,
    ncols=len(plot_cols),
    figsize=(21, 8.5),
    dpi=300,
    sharex=True,
    sharey=True,
)
axes_flat = axes.ravel()
panels = ["a", "b", "c"]

for idx, (ax, panel_lbl, col) in enumerate(zip(axes_flat, panels, plot_cols)):
    col_min = float(gdf[col].min())
    col_max = float(gdf[col].max())

    gdf.plot(
        column=col,
        ax=ax,
        cmap=cmap,
        vmin=col_min,
        vmax=col_max,
        edgecolor="#2b2b2b",
        linewidth=0.45,
        missing_kwds={"color": "#eeeeee", "edgecolor": "#888888", "hatch": "///", "label": list_of_cols[col]},
    )

    # Tropic of Capricorn reference line
    ax.axhline(
        TROPIC_OF_CAPRICORN,
        color="#111111",
        linestyle="--",
        linewidth=1.35,
        zorder=5,
    )
    xlim = ax.get_xlim()
    
    # Crisp degree grid & explicit ticks on all panels
    ax.grid(True, which="major", linestyle=":", linewidth=0.75, color="#555555", alpha=0.55, zorder=4)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{abs(int(x))}°{'W' if x < 0 else ('E' if x > 0 else '')}")
    )
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda y, _: f"{abs(int(y))}°{'S' if y < 0 else ('N' if y > 0 else '')}")
    )
    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        length=5,
        width=1.0,
        labelsize=9,
        labelbottom=True,
        labelleft=True,
        top=False,
        right=False,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Per-panel colorbar scaled to this column's actual min/max
    norm = plt.Normalize(vmin=col_min, vmax=col_max)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.025, shrink=0.55, aspect=18)
    # 10 evenly spaced ticks across this panel's scale
    cbar.locator = mticker.MaxNLocator(nbins=9)  # up to 10 intervals/ticks, or use explicit 10 ticks:
    cbar.set_ticks(np.linspace(col_min, col_max, 10))
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    cbar.update_ticks()
    #cbar.set_label(col, fontsize=8.5, fontweight="bold")

    ax.set_title(f"({panel_lbl}) {list_of_cols[col]}", fontsize=11.5, fontweight="bold", pad=10)
    #if idx in (2, 3):
    #    ax.set_xlabel("Longitude", fontsize=10, fontweight="bold", labelpad=6)
    #if idx in (0, 2):
    #    ax.set_ylabel("Latitude", fontsize=10, fontweight="bold", labelpad=6)

tropic_handle = Line2D(
    [0], [0], color="#111111", linestyle="--", linewidth=1.35, label="Tropic of Capricorn (23.44°S)"
)

fig.suptitle(
    "Spatial Acceleration of Dryness Risk Across Cental South America Ecoregions, 2005-2025",
    fontsize=15,
    fontweight="bold",
    y=0.98,
)
fig.text(
    0.5,
    0.935,
    "Fixed vs. moving VPD breach-area within-month double differences (a, b) and rolling quadratic curvature γ (c)  |  Dashed line: Tropic of Capricorn (23.44°S)",
    ha="center",
    fontsize=10.5,
    style="italic",
    color="#444444",
)
cap_ax = fig.add_axes([0.06, 0.015, 0.89, 0.11])
cap_ax.axis("off")
spatial_caption = (
    r"$\mathbf{Spatial\ VPD\ breach-area\ acceleration\ across\ ecoregions\ (per-panel\ color\ scales; dashed\ line\ =\ 23.44^\circ S).}$"
    "\n"
    r"$\mathbf{Panel\ (a)\ [Fixed\ \Delta^2]:}$ Median within-month year-on-year double differences under the 1979–2000 baseline, capturing local shock swings."
    "\n"
    r"$\mathbf{Panel\ (b)\ [Moving\ \Delta^2]:}$ Same non-smooth within-month double difference under annually updating thresholds, highlighting shift-sensitive zones."
    "\n"
    r"$\mathbf{Panel\ (c)\ [Moving\ \gamma]:}$ Quadratic trend curvature under rolling thresholds, showing smooth long-run acceleration across the geography."
)

cap_ax.text(
    0.0,
    2.8,
    spatial_caption,
    transform=cap_ax.transAxes,
    va="top",
    ha="left",
    fontsize=9.2,
    linespacing=1.4,
    color="#222222",
    bbox=dict(
        boxstyle="round,pad=0.6,rounding_size=0.15",
        facecolor="#f8f9fa",
        edgecolor="#dcdcdc",
        linewidth=0.9,
    ),
)
fig.subplots_adjust(left=0.06, right=0.95, top=1.25, bottom=0.06, wspace=0.26, hspace=0.24)
plt.show()


#%% building the ranks

top_k = 15

# Ensure zone_color_df index is int for clean lookup with eco_names

specs = [
    ("Top 15 Fixed - Explicit", fx_accel_median, "Fix. Hist. Sec. Diff (median)"),
    ("Top 15 Moving - Explicit", mv_accel_median, "Mov. Hist. Sec. Diff (median)"),
    ("Top 15 Moving - Quad", mvcoefs_df["gamma"], "Mov. Hist. Quad. Curve"),
]

# 1. Build a clean side-by-side DataFrame for inspection / CSV / image export
side_by_side = {}
ranked_blocks = {}

for label, series, hex_col in specs:
    s = pd.to_numeric(series.squeeze(), errors="coerce")
    s.index = s.index.astype(int)
    top_idx = s.sort_values(ascending=False).head(top_k).index

    names = [str(eco_names[i]) for i in top_idx]
    vals = [round(float(s.loc[i]), 4) for i in top_idx]

    ranked_blocks[label] = pd.DataFrame({
        "Rank": range(1, len(top_idx) + 1),
        "EcoID":top_idx,
        "Ecoregion": names,
        "Value": vals})

    side_by_side[f"{label} (Ecoregion)"] = names

linkedin_df = pd.DataFrame(side_by_side, index=range(1, top_k + 1))
linkedin_df.index.name = "Rank"

#%% we want to have the colour red for regions in all three lists and orange for those in two lists, and yellow for one list
ids=[]
for block in ranked_blocks:
    ids.append(ranked_blocks[block][["EcoID","Rank"]])
    
ids = pd.concat(ids,axis=0)
ids = ids.groupby("EcoID").count()

plotids = pd.concat([eco_zones,ids],axis=1)
plotids["Rank"] = plotids["Rank"].fillna(9).astype(int)
plotids = plotids.sort_values(by="Rank",ascending=False)
#%%
gdf=plotids.copy()
COLOR_MAP = {
    3: "maroon",
    2: "coral",
    1: "khaki",
    9: "peru",
}

# Swap to the commented labels below if posting directly to LinkedIn public feed
#LABEL_MAP = {
#    3: "Tier 1 (Rank 3): Kinda fucked",
#    2: "Tier 2 (Rank 2): Pretty fucking risky",
#    1: "Tier 3 (Rank 1): Fucking risky",
#    9: "Unranked (Rank 9): I don't trust them",
#}
# LinkedIn-friendly drop-in alternative:
LABEL_MAP = {
     3: "Tier 1: Severe Accelerated Atmos. Dry",
     2: "Tier 2: High Accelerated Atmos. Dry",
     1: "Tier 3: Moderate Accelerated Atmos. Dry",
     9: "Outside Top 15",
 }

gdf_plot = gdf.copy()
gdf_plot["plot_color"] = gdf_plot["Rank"].map(COLOR_MAP).fillna("aliceblue")

# 2. Figure Setup (4:3 or 5:4 ratio works great on LinkedIn desktop & mobile)
fig, ax = plt.subplots(figsize=(10.5, 11.2), dpi=300)
fig.patch.set_facecolor("white")

# Reserve clean bottom margin for the caption box
fig.subplots_adjust(left=0.10, right=0.95, top=0.95, bottom=0.19)

# 3. Plot Ecoregions
gdf_plot.plot(
    ax=ax,
    color=gdf_plot["plot_color"],
    edgecolor="#5a6570",
    linewidth=0.55,
    zorder=2,
)

# Subtle emphasis border around Top 15 zones so they pop against aliceblue
top15 = gdf_plot[gdf_plot["Rank"].isin([1, 2, 3])]
top15.boundary.plot(
    ax=ax,
    color="#2b2b2b",
    linewidth=0.85,
    zorder=3,
)

# Optional: Tropic of Capricorn reference line (matches your earlier 3-panel map)
ymin, ymax = ax.get_ylim()
if ymin <= -23.44 <= ymax:
    ax.axhline(
        -23.44,
        color="#333333",
        linestyle="--",
        linewidth=0.95,
        alpha=0.75,
        zorder=4,
    )
    xmin, xmax = ax.get_xlim()
    ax.text(
        xmin + 0.02 * (xmax - xmin),
        -23.44 + 0.45,
        "23.44°S (Tropic of Capricorn)",
        fontsize=8.5,
        color="#333333",
        style="italic",
        zorder=5,
    )

# 4. Coordinate Ticks & Clean Grid
ax.set_facecolor("#f4f6f8")  # Soft ocean/background contrast so aliceblue stands out
ax.grid(True, linestyle=":", linewidth=0.6, color="#b0b8c0", alpha=0.7, zorder=1)
ax.set_axisbelow(True)

ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
ax.xaxis.set_major_formatter(
    mticker.FuncFormatter(
        lambda x, _: f"{abs(int(x))}°W" if x < 0 else f"{int(x)}°E"
    )
)
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(
        lambda y, _: (
            f"{abs(int(y))}°S"
            if y < 0
            else (f"{int(y)}°N" if y > 0 else "0°")
        )
    )
)
ax.tick_params(axis="both", labelsize=9.5, colors="#333333", length=4)

for spine in ax.spines.values():
    spine.set_edgecolor("#888888")
    spine.set_linewidth(0.8)

# 5. Legend
legend_handles = [
    mpatches.Patch(
        facecolor=COLOR_MAP[r],
        edgecolor="#2b2b2b" if r != 9 else "#5a6570",
        linewidth=0.8,
        label=LABEL_MAP[r],
    )
    for r in [3, 2, 1, 9]
]

leg = ax.legend(
    handles=legend_handles,
    loc="lower right",
    frameon=True,
    facecolor="white",
    edgecolor="#cccccc",
    framealpha=0.95,
    fontsize=8,
    title="Risk Tiers",
    title_fontsize=9,
    borderpad=0.7,
    labelspacing=0.55,
)
leg.get_title().set_fontweight("bold")

# 6. Title & Subtitle
fig.suptitle(
    "Top 15 Ecoregions in Central South America, \n based on their Risk of Atmospheric Dryness (2005-2025)",
    fontsize=14,
    fontweight="bold",
    y=0.955,
    color="#111111",
)
fig.text(
    0.525,
    0.922,
    "",
    ha="center",
    fontsize=9.8,
    style="italic",
    color="#4a4a4a",
)



SHORT_NAMES = {
    "Peruvian Yungas": "Peruvian Yungas",
    "Beni savanna": "Beni Savanna",
    "Chiquitano dry forests": "Chiquitano Dry For.",
    "Paraná flooded savanna": "Paraná Flooded Sav.",
    "Sechura desert": "Sechura Desert",
    "Iquitos várzea": "Iquitos Várzea",
    "Cerrado": "Cerrado",
    "Brazilian Atlantic dry forests": "Atl. Dry Forests",
    "Maranhão Babaçu forests": "Maranhão Babaçu",
    "Tocantins/Pindare moist forests": "Tocantins-Pindaré For.",
    "Humid Chaco": "Humid Chaco",
    "Xingu-Tocantins-Araguaia moist forests": "Xingu-Tocantins-Arag.",
    "Mato Grosso tropical dry forests": "Mato Grosso Dry For.",
    "Tapajós-Xingu moist forests": "Tapajós-Xingu For.",
    "Caatinga": "Caatinga",
    "Dry Chaco": "Dry Chaco",
    "Southern Andean steppe": "S. Andean Steppe",
    "Uruguayan savanna": "Uruguayan Savanna",
    "Pantanal": "Pantanal",
    "Central Andean dry puna": "Central Andean Puna",
    "Juruá-Purus moist forests": "Juruá-Purus For.",
    "Ucayali moist forests": "Ucayali For.",
    "Purus-Madeira moist forests": "Purus-Madeira For.",
    "Madeira-Tapajós moist forests": "Madeira-Tapajós For.",
    "Southwest Amazon moist forests": "SW Amazon For.",
    "Monte Alegre várzea": "Monte Alegre Várzea",
    "Purus várzea": "Purus Várzea",
}

high_rank = plotids[plotids["Rank"] <= 3].copy()
placed_boxes = []

# Render once so we have pixel dimensions for collision checks
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

for _, row in high_rank.iterrows():
    if row.geometry is None or row.geometry.is_empty:
        continue

    anchor = row.geometry.representative_point()
    ax_x, ax_y = anchor.x, anchor.y
    label = SHORT_NAMES.get(row["ECO_NAME"], row["ECO_NAME"])

    # Slight vertical stagger if a label box overlaps an already-placed label
    dy_deg = 0.0
    ann = ax.annotate(
        label,
        xy=(ax_x, ax_y),
        xytext=(ax_x, ax_y + dy_deg),
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#111111",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="#666666",
            linewidth=0.5,
            alpha=0.88,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color="#444444",
            linewidth=0.6,
            shrinkA=0,
            shrinkB=2,
        ),
        zorder=6,
    )

    fig.canvas.draw()
    bbox = ann.get_window_extent(renderer=renderer).expanded(1.06, 1.15)

    step = 0.65
    direction = 1.0
    tries = 0
    while any(bbox.overlaps(prev) for prev in placed_boxes) and tries < 14:
        tries += 1
        sign = direction if tries % 2 == 1 else -direction
        dy_deg = sign * step * ((tries + 1) // 2)
        ann.set_position((ax_x, ax_y + dy_deg))
        fig.canvas.draw()
        bbox = ann.get_window_extent(renderer=renderer).expanded(1.06, 1.15)

    placed_boxes.append(bbox)
plt.show()

#%%
# 2. Format a compact plain-text snapshot ready to copy-paste into LinkedIn
lines = ["Top 15 Highest-Acceleration / Curvature Ecoregions (Central South America):", ""]
for rank in range(1, top_k + 1):
    row_parts = []
    for label, _, _ in specs:
        b = ranked_blocks[label]
        r = b.loc[b["Rank"] == rank].iloc[0]
        row_parts.append(f"{r['Ecoregion']} [{r['Map Hex']}]")
    lines.append(f"{rank:2d}. " + " | ".join(row_parts))

linkedin_post_table = "\n".join(lines)
print(linkedin_post_table)

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
#%%

fig, ax = plt.subplots(figsize=(15.5, 8.2), dpi=300)
ax.axis("off")

col_labels = ["Rank", "Spatial Breach Δ² (fix.)", "Spatial Breach Δ² (mov.)", "Quad. Coeff. of Time Trend"]
metric_keys = [
    "Top 15 Fixed - Explicit",
    "Top 15 Moving - Explicit",
    "Top 15 Moving - Quad",
]

cell_text = []
for rank in range(1, top_k + 1):
    row_vals = [str(rank)]
    for k in metric_keys:
        eco_name = ranked_blocks[k].iloc[rank - 1]["Ecoregion"]
        # Leave leading spaces for the inline color square patch
        row_vals.append(f"     {eco_name}")
    cell_text.append(row_vals)

tbl = ax.table(
    cellText=cell_text,
    colLabels=col_labels,
    loc="center",
    cellLoc="left",
    colWidths=[0.07, 0.31, 0.31, 0.31],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# ~1.5x–2.0x row height gives roughly half a line of breathing room above & below text
row_scale = 2.0
tbl.scale(1, row_scale)

for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#d8dee6")
    cell.set_linewidth(0.7)
    if r == 0:
        cell.set_facecolor("#1f2937")
        cell.set_text_props(color="white", fontweight="bold", va="center")
    else:
        cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")
        cell.set_text_props(color="#111827", va="center")
        if c == 0:
            cell.get_text().set_ha("center")
            cell.get_text().set_fontweight("bold")

# Draw figure so cell bounding boxes are resolved, then add color squares
fig.canvas.draw()
renderer = fig.canvas.get_renderer()



ax.set_title(
    "Top 15 High-Risk Ecoregions by Acceleration & Curvature Metric",
    fontsize=13,
    fontweight="bold",
    pad=8,
)
plt.subplots_adjust(left=0.01, right=0.99, top=0.75, bottom=0.01)
fig.savefig("top15_ecoregions_linkedin_table.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.show()

#%%
for rank in range(1, top_k + 1):
    for col_idx, k in enumerate(metric_keys, start=1):
        cell = tbl[(rank, col_idx)]
        hex_color = ranked_blocks[k].iloc[rank - 1]["Map Hex"]
        bbox = cell.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())

        sq_size = min(bbox.height * 0.42, bbox.width * 0.045)
        sq_x = bbox.x0 + bbox.width * 0.025
        sq_y = bbox.y0 + (bbox.height - sq_size) / 2.0

        rect = Rectangle(
            (sq_x, sq_y),
            sq_size,
            sq_size,
            transform=ax.transAxes,
            facecolor=hex_color,
            edgecolor="#222222",
            linewidth=0.6,
            clip_on=False,
            zorder=10,
        )
        ax.add_patch(rect)
