#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 09:54:50 2026

@author: darkmage
"""
import xarray
import cupy as cp
drive_path=""

hist_start_year=1979
hist_end_year=2000
#spatial_slice=2
margin_of_days=5

import glob
import os
import geopandas as gpd
import xarray as xr
import rioxarray  # noqa: F401
import numpy as np
import pandas as pd

#%% make ecoregions time series
class make_eco_regions:
    def __init__(
        self,
        drive_path,
        metric_str="vpd_max",
        shapefile_path=None,
        fx_path=None,do_mv=True,
        do_fx=True
    ):
        if shapefile_path is None:
            shapefile_path = f"{drive_path}/eco_regions_centralSA/SA_Ecoregions_Clipped.shp"
        eco_zones = gpd.read_file(shapefile_path, encoding="ISO-8859-1")
        self.eco_zones = eco_zones[["geometry", "ECO_NAME", "ECO_ID"]].set_index("ECO_ID")
        self.crs = eco_zones.crs or "EPSG:4326"
        
        self.do_mv, self.do_fx = do_mv, do_fx
        if self.do_fx:
            if fx_path is None:
                fx_path = f"{drive_path}/{metric_str}/brazil/fixed_vpd_breaches_window5.nc"
    
            fx_ds = xr.open_dataset(fx_path)
            fx_ds = fx_ds.sortby(["lat","lon"]).rename({"lat": "y", "lon": "x"})
            fx_var = list(fx_ds.data_vars)[0]
            self.fx_da = (
                fx_ds[fx_var]
                .rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
                .rio.write_crs(self.crs, inplace=False)
            )
            #self.fx_da = self.fx_da.astype("float32")
            fx_ds.close()
            del fx_ds

        if self.do_mv:        
            mv_list = []
            for i in [1, 2, 3, 4]:
                pattern = (
                    f"{drive_path}/{metric_str}/brazil/moving_threshold_window5_delta20/"
                    f"breach_excess/slice{i}_upperbreaches_*.nc"
                )
                mv_list.extend(glob.glob(pattern))
    
            mv_ds = xr.open_mfdataset(sorted(mv_list), combine="by_coords")
            mmdd = mv_ds["time"].dt.strftime("%m-%d")
            mv_ds = mv_ds.where(mmdd != "02-29", drop=True)
            del mv_list, mmdd
            mv_ds = mv_ds.sortby(["lat","lon"]).rename({"lat": "y", "lon": "x"})
            mv_var = list(mv_ds.data_vars)[0]
            self.mv_da = (
                mv_ds[mv_var]
                .rio.set_spatial_dims(x_dim="x", y_dim="y", inplace=False)
                .rio.write_crs(self.crs, inplace=False)
            )
            mv_ds.close()
            
            del mv_ds
        del eco_zones

    def make_zones_ncdfs(self, save_path,do_mv=True,do_fx=True,do_thresh=False):
        os.makedirs(save_path, exist_ok=True)
        self.list_of_ecozones = sorted(self.eco_zones.index.unique().tolist())
        #y_is_desc = self.fx_da.y.values[0] > self.fx_da.y.values[-1]
        for x in self.list_of_ecozones:
            row = self.eco_zones.loc[x]
            geo = row["geometry"].iloc[0] if hasattr(row["geometry"], "iloc") else row["geometry"]
            minx, miny, maxx, maxy = geo.bounds
            y_slice = slice(miny, maxy)
            x_slice = slice(minx, maxx)
            if do_fx==True:
                fx_sel = self.fx_da.sel(y=y_slice, x=x_slice).rio.write_crs(self.crs, inplace=False)
                fx_sel = fx_sel.astype("float32")
                clip_fx = fx_sel.rio.clip([geo], crs=self.crs, drop=True)
                clip_fx.to_netcdf(os.path.join(save_path, f"fixed_{x}.nc"))
                del fx_sel, clip_fx
            if do_mv==True:
                mv_sel = self.mv_da.sel(y=y_slice, x=x_slice).rio.write_crs(self.crs, inplace=False)
                clip_mv = mv_sel.rio.clip([geo], crs=self.crs, drop=True)
                clip_mv.to_netcdf(os.path.join(save_path, f"moving_{x}.nc"))
                del mv_sel, clip_mv
            
    
                
                
    def calculate_breach_shares(self,zones_path,hist_flag,n=5):
        """load them one by one and do
           for moving, we have them 0,1
           for fixed, they are true or false
        """
        
        if hist_flag=="fixed":
            v = "breach_vpd_max"
            zones_list = glob.glob(zones_path+"_*.nc")
            #op_flag = "boolean"
        elif hist_flag == "moving":
            v = "upper_breach"
            zones_list = glob.glob(zones_path+"_*.nc")
            #op_flag = "binary"
        else:
            raise ValueError("yea, you gotta choose fixed or moving reference, brv")
        zones_dict = {}    
        ## you have to keep the zone ID, the date, and the daily values
        if n>0:
            zones_list = zones_list[:n]
        else:
            zones_list = zones_list
        d = []
        for z in zones_list:
            x = xarray.open_dataset(z)
            z_name = z.split("/")[-1].split("_")[-1].split(".")[0]
            if len(d)>0:
                None
            else:
                d = x.time.dt.strftime("%Y-%m-%d").values
            self.xcp = cp.array(x[v].values)
            #den count all non-nan values = total_size - countnan
            den = cp.sum(~cp.isnan(self.xcp),axis=(1, 2)).astype(cp.float32)
            self.s = cp.nansum(self.xcp,axis=(1,2))
            del self.xcp
            self.s = self.s / den
            zones_dict[z_name]=self.s
        return zones_dict,d

#%%
t=make_eco_regions(drive_path=drive_path)
t.make_zones_ncdfs(save_path=drive_path+"/portfolio_components/fixed_vs_moving_highvpd/eco_zones_pickles/",do_mv=False)

#%%
t=make_eco_regions(drive_path=drive_path)
z,d=t.calculate_breach_shares(zones_path=drive_path+"/portfolio_components/fixed_vs_moving_highvpd/eco_zones_pickles/moving",hist_flag="moving",n=0)
l,d=t.calculate_breach_shares(zones_path=drive_path+"/portfolio_components/fixed_vs_moving_highvpd/eco_zones_pickles/fixed",hist_flag="fixed",n=0)
#%%
def to_numpy_dict(d):
    return {
        k: v.get() if isinstance(v, cp.ndarray) else np.asarray(v)
        for k, v in d.items()
    }


df_l = pd.DataFrame(to_numpy_dict(l))
df_l["date"]=d
df_z = pd.DataFrame(to_numpy_dict(z))
df_z["date"]=d

df_l.to_csv(drive_path+"/portfolio_components/fixed_vs_moving_highvpd/timeseries_fixed.csv",index=False)
df_z.to_csv(drive_path+"/portfolio_components/fixed_vs_moving_highvpd/timeseries_moving.csv",index=False) ## I HAVE CHECKED THIS!!

#%% make the moving thresholds time series

thresholds_path = glob.glob(drive_path+"/vpd_max/brazil/moving_threshold_window5_delta20/slice*.nc")
def make_zones_thresholds(thresholds_path):
    shapefile_path = f"{drive_path}/eco_regions_centralSA/SA_Ecoregions_Clipped.shp"
    eco_zones = gpd.read_file(shapefile_path, encoding="ISO-8859-1")
    eco_zones = eco_zones[["geometry", "ECO_NAME", "ECO_ID"]].set_index("ECO_ID")
    crs = eco_zones.crs or "EPSG:4326"
    list_of_ecozones = sorted(eco_zones.index.unique().tolist())
    load_xr = xarray.open_mfdataset(thresholds_path)
    load_xr = load_xr.sortby(["lat","lon"]).rename({"lat": "y", "lon": "x"})
    load_xr = load_xr.rio.write_crs(crs,inplace=False)
    zone_ups = {}
    for zone in list_of_ecozones:
        row = eco_zones.loc[zone]
        geo = row["geometry"].iloc[0] if hasattr(row["geometry"], "iloc") else row["geometry"]
        minx, miny, maxx, maxy = geo.bounds
        y_slice = slice(miny, maxy)
        x_slice = slice(minx, maxx)
        cl = load_xr.sel(y= y_slice, x = x_slice).rio.clip([geo],crs=crs, drop=True)
        m = cl["upper"].values
        del cl
        mns = np.nanmean(m,axis=(1,2))
        del m
        zone_ups[zone] = mns
        
    return zone_ups

test = make_zones_thresholds(thresholds_path)
#%%

thresholds_path = glob.glob(drive_path+"/vpd_max/brazil/moving_threshold_window5_delta20/slice1*.nc")
load_xr = xarray.open_mfdataset(thresholds_path)
thresholds_timeseries = pd.DataFrame(index=load_xr.time)

for key in test:
    thresholds_timeseries[key] = test[key]
thresholds_timeseries.to_csv(drive_path+"/vpd_max/brazil/moving_threshold_window5_delta20/ecoregions_threshold_timeseries.csv")

#%%
"""
the goal is to see how the thresholds have moved over time for the 52 zones, 
for each month. so i want to see jan, feb, mar, and so on separately 
"""

#%%
"""
print(mv_geq_fx_accel.index)
Index(['439', '440', '441', '443', '445', '469', '476', '481', '482', '493',
       '497', '500', '504', '505', '507', '512', '529', '540', '567', '571',
       '575', '576', '578', '584', '585', '586', '587', '588', '589', '592',
       '596'],
      dtype='str')

The top 10 for accel: 
540  :  Maranhão Babaçu forests
508  :  Tocantins/Pindare moist forests
524  :  Brazilian Atlantic dry forests
507  :  Tapajós-Xingu moist forests
481  :  Mato Grosso tropical dry forests
518  :  Xingu-Tocantins-Araguaia moist forests
565  :  Beni savanna
529  :  Chiquitano dry forests
469  :  Iquitos várzea
476  :  Madeira-Tapajós moist forests
The top 10 for gamma: 
584  :  Pantanal
505  :  Southwest Amazon moist forests
496  :  Purus várzea
497  :  Purus-Madeira moist forests
474  :  Juruá-Purus moist forests
469  :  Iquitos várzea
493  :  Peruvian Yungas
512  :  Ucayali moist forests
482  :  Monte Alegre várzea
565  :  Beni savanna
"""
