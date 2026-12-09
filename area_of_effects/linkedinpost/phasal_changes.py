import xarray
import cupy as cp
import numpy as np
from cupy.lib.stride_tricks import sliding_window_view as rolling
import glob
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, Normalize

drive_path="<insert main netcdf and zarr path>"

hist_start_year=1979
hist_end_year=2000
#spatial_slice=2
margin_of_days=5

#%%

metric_str="vpd_max"
zarr_path=f"{drive_path}/{metric_str}/brazil/vpd_processed_batches/"


#%% fixed and rolling phasal maps

class fixed_vs_rolling:
    def __init__(
        self,
        metric_str,
        hist_start_year,
        hist_end_year,
        present_start_year,
        present_end_year,
        margin_of_days,
        fixed_path_flag
    ):
        self.metric_str = metric_str
        self.hist_start_year, self.hist_end_year = hist_start_year, hist_end_year
        self.present_start_year, self.present_end_year = present_start_year, present_end_year
        self.margin_of_days = int(margin_of_days)
        self.fixed_path_flag=fixed_path_flag
        
    def _load_fixed_history(self):
        zarr_paths = [
            f"{zarr_path}/slice{self.spatial_slice}_yearly_{self.metric_str}_brazil_{year}.zarr"
            for year in range(self.hist_start_year, self.hist_end_year + 1)
        ]
        ds = xarray.open_mfdataset(zarr_paths, engine="zarr", combine="by_coords")
        mmdd = ds.time.dt.strftime("%m-%d")
        history_fixed_zarr = ds.where(mmdd != "02-29", drop=True)

        a = history_fixed_zarr[self.metric_str].values
        a = cp.array(a)
        n_days, n_x, n_y = a.shape[0], a.shape[1], a.shape[2]
        adding_year_dim = a.reshape((n_days // 365, 365, n_x, n_y))
        padding_ends = cp.pad(
            adding_year_dim,
            ((0, 0), (self.margin_of_days, self.margin_of_days), (0, 0), (0, 0)),
            mode="wrap",
        )
        del adding_year_dim

        window_shape = 2 * self.margin_of_days + 1
        pm_days_margins = rolling(padding_ends, window_shape=window_shape, axis=1)
        flat_the_years = cp.moveaxis(pm_days_margins, -1, 1)

        percentiles_list = []
        for i in range(0, n_x, 10):
            section_along_x = flat_the_years[:, :, :, i : i + 10, :]
            x_len = section_along_x.shape[3]
            section_along_x = cp.reshape(section_along_x, (-1, 365, x_len, n_y))
            percentile = cp.percentile(section_along_x, q=self.percentile, axis=0)
            percentiles_list.append(percentile)

        self.result = cp.concatenate(percentiles_list, axis=1)

        self.fixed_thresholds = ds.sel(time=slice("1995-01-01", "1995-12-31"))
        spatial_dims = [d for d in self.fixed_thresholds.dims if d != "time"]
        self.fixed_thresholds[self.metric_str] = (
            ("time", *spatial_dims),
            self.result.get(),
        )
        self.fixed_thresholds = self.fixed_thresholds.drop_vars(
            [v for v in self.fixed_thresholds.data_vars if v != self.metric_str]
        )
        self.fixed_thresholds["mmdd"] = self.fixed_thresholds.time.dt.strftime("%m-%d")

        out_nc = (
            f"{drive_path}/{self.metric_str}/brazil/"
            f"slice{self.spatial_slice}_fixed_thresholds_{self.breach_type}{self.metric_str}_window{self.margin_of_days}.nc"
        )
        self.fixed_thresholds.to_netcdf(out_nc, encoding={self.metric_str: {"zlib": True, "complevel": 4}})

    def _identify_fixed_breach(self):
        if self.fixed_path_flag != None:
            self._load_fixed_breach()
        elif self.fixed_path_flag==None:
            self._make_fixed_breach()

    def _load_fixed_breach(self):
        print("loading fixed")
        fx = glob.glob(self.fixed_path_flag+"*.nc")
        self.fixed_breach_ds = xarray.open_mfdataset(fx)
        self.fx_phases= self._make_phasal_counts(breach_var=list(self.fixed_breach_ds.keys())[0],breach_ds=self.fixed_breach_ds)
    
    
    def _make_fixed_breach(self):
        self._load_fixed_history()
        print("making fixed")
        zarr_paths = [
            f"{zarr_path}/slice{self.spatial_slice}_yearly_{self.metric_str}_brazil_{year}.zarr"
            for year in range(self.present_start_year, self.present_end_year + 1)
        ]

        ds = xarray.open_mfdataset(zarr_paths, engine="zarr", combine="by_coords")
        ds = ds.sel(time=slice(f"{self.present_start_year}-01-01", f"{self.present_end_year}-12-31"))
        mmdd = ds.time.dt.strftime("%m-%d")
        ds = ds.where(mmdd != "02-29", drop=True)

        full_ds = ds[self.metric_str].values
        if full_ds.shape[0] % 365 != 0:
            raise ValueError("The number of years is not an integer!")
        no_of_years = full_ds.shape[0] // 365

        thresh_nc = (
            f"{drive_path}/{self.metric_str}/brazil/"
            f"slice{self.spatial_slice}_fixed_thresholds_{self.breach_type}{self.metric_str}_window{self.margin_of_days}.nc"
        )
        fixed_thresholds = xarray.open_dataset(thresh_nc)
        fixed_thresholds["mmdd"] = fixed_thresholds.time.dt.strftime("%m-%d")
        fixed_thresholds = fixed_thresholds.set_coords("mmdd").sortby("mmdd")

        thresh_365 = fixed_thresholds[self.metric_str].values
        thresh_365 = np.tile(thresh_365, (no_of_years, 1, 1))

        if self.breach_type == "upper":
            self.breach = full_ds > thresh_365
        elif self.breach_type == "lower":
            self.breach = full_ds < thresh_365
        else:
            raise ValueError("breach_type must be 'upper' or 'lower'")

        self.breach_da = xarray.DataArray(
            self.breach,
            dims=ds[self.metric_str].dims,
            coords={d: ds[d] for d in ds[self.metric_str].dims},
            name=f"breach_{self.metric_str}",
        )
        self.fixed_breach_ds = self.breach_da.to_dataset()
        self.fx_phases=self._make_phasal_counts(breach_var=list(self.fixed_breach_ds.keys())[0],breach_ds=self.fixed_breach_ds)
        
    def _identify_moving_breach(self):
        mv=glob.glob(drive_path+metric_str+f"/brazil/moving_threshold_window{self.margin_of_days}_delta20/breach_excess/masked_moving_breaches/maskedslice{self.spatial_slice}moving_*.nc")
        mv=xarray.open_mfdataset(mv)
        mmdd=mv.time.dt.strftime("%m-%d")
        mv=mv.where(mmdd != "02-29", drop=True)
        self.mv_var=list(mv.keys())[0]
        
        if self.breach_type=="upper":
            self.moving_breach_ds = (mv[self.mv_var]>0).astype(int)
        elif self.breach_type=="lower":
            self.moving_breach_ds = (mv[self.mv_var]<=0).astype(int)
        self.mv_phases=self._make_phasal_counts(breach_var=self.mv_var,breach_ds=self.moving_breach_ds)

    def _make_phasal_counts(self,breach_var,breach_ds):
        self.breach_ds = breach_ds
        self.breach_var = breach_var
        time_slices_list = [
            ("2005-01-01", "2010-12-31"),
            ("2011-01-01", "2015-12-31"),
            ("2016-01-01", "2021-12-31"),
            ("2022-01-01", "2025-12-31"),
        ]

        ds_sum = self.breach_ds.assign_coords(month_pair=((self.breach_ds.time.dt.month - 1) // 2) + 1)
        self.computed_slices = []

        for start_str, end_str in time_slices_list:
            sliced = ds_sum.sel(time=slice(pd.to_datetime(start_str), pd.to_datetime(end_str)))
            try:
                events = sliced[self.breach_var].astype("float32")
            except:
                events = sliced.astype("float32")
            bimonthly_sum = events.groupby("month_pair").sum(dim="time", skipna=True).compute()
            self.computed_slices.append((f"{start_str[:4]}–{end_str[:4]}", bimonthly_sum))
            
        return self.computed_slices
            

    def _count_breach_events(self):
       
        #self.fixed_slices = []
        self.moving_slices = []
        self.full_fixed_ds =[]
        self._identify_fixed_breach()
        
        for self.spatial_slice in [1, 2, 3, 4]:
            #self._load_fixed_history()
            #self._identify_fixed_breach()
            #self.full_fixed_ds.append(self.fixed_breach_ds) ##is saved as  fixed breaches
            #self.fixed_slices.append((self.spatial_slice, self.computed_slices))
            self._identify_moving_breach()
            #self.fixed_slices.append((self.spatial_slice,self.fx_phases))
            self.moving_slices.append((self.spatial_slice,self.mv_phases))

        return self.fx_phases, self.moving_slices
    
    def _merge_the_slices(self,all_slices):
        """Stitch spatial slices 1..4 into a single mosaic DataArray per time window."""
        self.all_slices = all_slices
        n_periods = len(self.all_slices[0][1])
        self.merged_slices = []
        self.global_max = 0.0

        for p_idx in range(n_periods):
            period_label = self.all_slices[0][1][p_idx][0]
            slice_das = [slice_list[p_idx][1] for _, slice_list in self.all_slices]

            # Combine non-overlapping lat/lon tiles into one seamless domain
            merged_da = xarray.combine_by_coords(slice_das, combine_attrs="drop_conflicts")
            if isinstance(merged_da, xarray.Dataset):
                merged_da = merged_da[list(merged_da.data_vars)[0]]

            p_max = float(np.nanmax(merged_da.values))
            if np.isfinite(p_max):
                self.global_max = max(self.global_max, p_max)

            self.merged_slices.append((period_label, merged_da))

        lons = self.merged_slices[0][1]["lon"].values
        lats = self.merged_slices[0][1]["lat"].values
        self.full_extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
        self.full_origin = "upper" if lats[0] > lats[-1] else "lower"
        return self.merged_slices
    
    def merge_the_slices(self, breach_type, percentile):
        self.breach_type = breach_type
        self.percentile = percentile
        fx,mv = self._count_breach_events()
        self.plot_fixed_slices = fx.copy()
        self.plot_moving_slices = self._merge_the_slices(mv)
        
        
    def _plot_the_slices(self,merged_slices,title_str,subtitle_flag,colors=["#f7fbff", "#fdbe85", "#e6550d", "#a63603"],
        subtitle="All spatial slices merged by bimonthly window and period, reference period = ",
        cbar_label="Total Breach Days"):
        self.merged_slices=merged_slices
        cmap = LinearSegmentedColormap.from_list("breach_full_cmap", colors)
        norm = Normalize(vmin=0.0, vmax=max(self.global_max, 1.0))
        month_pair_labels = [
    "Jan–Feb", "Mar–Apr", "May–Jun",
    "Jul–Aug", "Sep–Oct", "Nov–Dec",
]
        n_cols = len(self.merged_slices)
        projection = ccrs.PlateCarree()
        fig, axes = plt.subplots(
            nrows=6,
            ncols=n_cols,
            figsize=(n_cols * 2.8, 13.5),
            dpi=300,
            subplot_kw={"projection": projection},
        )
        fig.patch.set_facecolor("white")
        axes = np.atleast_2d(axes).reshape(6, n_cols)
        
        
        for ax in axes.ravel():
            ax.set_facecolor("white")

        last_im = None
        for col_idx, (period_label, merged_da) in enumerate(self.merged_slices):
            for row_idx, mm_pair in enumerate(range(1, 7)):
                ax = axes[row_idx, col_idx] if n_cols > 1 else axes[row_idx]
                ax.set_extent(self.full_extent, crs=projection)
                ax.set_facecolor("#DCEEFB")
    
                #ax.add_feature(land_bg, zorder=0)
                #ax.add_feature(ocean, zorder=1)

                grid_2d = merged_da.sel(month_pair=mm_pair).transpose("lat", "lon").values
                last_im = ax.imshow(
                    grid_2d,
                    origin=self.full_origin,
                    extent=self.full_extent,
                    cmap=cmap,
                    norm=norm,
                    transform=projection,
                    interpolation="nearest",
                    zorder=2
                )

                #ax.add_feature(states, zorder=3)
                #ax.add_feature(borders, zorder=4)
                #ax.add_feature(coastline, zorder=5)
    
                gl = ax.gridlines(crs=projection, draw_labels=False, linewidth=0.25, color="#CBD5E1", alpha=0.65, linestyle="-", zorder=6)
                gl.xlocator = mticker.MultipleLocator(0.1)
                gl.ylocator = mticker.MultipleLocator(0.1)
    
                ax.set_xticks([])
                ax.set_yticks([])
    

                if row_idx == 0:
                    ax.set_title(period_label, fontsize=11, fontweight="bold", color="#0F172A", pad=8)
                if col_idx == 0:
                    ax.text(
                        -0.06,
                        0.5,
                        month_pair_labels[row_idx],
                        transform=ax.transAxes,
                        ha="right",
                        va="center",
                        fontsize=10.5,
                        fontweight="bold",
                        color="#1E293B",
                    )
        lon_min, lon_max, lat_min, lat_max = self.full_extent
        ns_span = abs(lat_max - lat_min)
        ew_span = abs(lon_max - lon_min)
        expanse_text = (
            f"Domain Expanse — N–S: {ns_span:.2f}° ({lat_min:.2f}° to {lat_max:.2f}°)  |  "
            f"E–W: {ew_span:.2f}° ({lon_min:.2f}° to {lon_max:.2f}°)  |  Grid: 0.1° spacing"
        )
        
        fig.text(0.04, 0.965,title_str, fontsize=16, fontweight="bold", color="#0F172A")
        fig.text(0.04, 0.942, f"Cumulative exceedance days above ± 5days threshold by bimonthly window and periods, \n reference window = {subtitle_flag}", fontsize=10.5, color="#475569")
        
        cbar_ax = fig.add_axes([0.25, 0.065, 0.50, 0.015])
        cbar = fig.colorbar(last_im, cax=cbar_ax, orientation="horizontal")
        cbar.set_label("Cumulative Breach Days", fontsize=10.5, fontweight="bold", color="#0F172A", labelpad=6)
        
        fig.text(0.50, 0.020, expanse_text, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#334155")
        
        plt.subplots_adjust(top=0.91, bottom=0.115, left=0.11, right=0.985, hspace=0.10, wspace=0.08)
        plt.show()
    def plot_fixed_phasal_changes(self,title_str,subtitle_flag):
        self._plot_the_slices(merged_slices=self.plot_fixed_slices,title_str=title_str,subtitle_flag=subtitle_flag)
        
    def plot_moving_phasal_changes(self,title_str,subtitle_flag):
        self._plot_the_slices(merged_slices=self.plot_moving_slices,title_str=title_str,subtitle_flag=subtitle_flag)
