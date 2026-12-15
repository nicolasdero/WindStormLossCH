import pandas as pd
import geopandas as gpd
import numpy as np
from climada.hazard import Hazard, Centroids
from scipy import sparse
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import copy
from climada.entity import ImpactFuncSet
from climada.engine import ImpactCalc

def request_data(year, spatial_extent):
    """
    Function to create a request dictionary for downloading windstorm footprints from the Copernicus Climate Data Store (CDS) for a given year and spatial extent.

    Parameters
    ----------
    year: int
        The year for which to request windstorm footprint data.

    spatial_extent: str
        The spatial extent for which to request windstorm footprint data. Valid values are "windstorm_footprint_area" and "full_domain".

    Returns
    -------
    data: dict
        A dictionary containing the request parameters for the CDS API.
    """
    data = {"product": "windstorm_footprint",
            "variable": "all",
            "tracking_algorithm": ["hodges"],
            "event_aggregation": "single_event",
            "windstorm_footprint_resolution": "original",
            "spatial_extent": spatial_extent,
            "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)]}

    return data

def find_duplicate_pairs(data, var, max_days = 3, strong = 15.0):
    """
    Function to find pairs of tracks whose Swiss footprints share identical strong cells. It solves the following problem: with 72-hour footprints, the same gust field over Switzerland 
    can be attached to two tracks.

    Parameters
    ----------
    data: xarray.core.dataset.Dataset
        The dataset containing the Swiss footprints of the tracks.

    var: str
        The variable name in the dataset that contains the Swiss footprints ("footprint" or "decontaminated_footprint" in this case).

    max_days: int, optional
        The maximum number of days between the central times of two tracks to consider them as potential duplicates. Default is 3 days (but is not arbitrary as it consists of the window 
        length. If two central times are more than 72 hours (3 days) apart, their windows don't overlap).

    strong: float, optional
        Gust threshold in m/s (default 15). Only cells where at least one of the two tracks reaches this value are compared; weaker cells are ignored.

    Returns
    -------
    pd.DataFrame
        One row per pair of tracks whose central times are at most max_days apart, sorted by decreasing similarity. "identical strong cells" is the share of the compared cells where the 
        two gusts differ by less than 0.01 m/s, i.e. come from the same ERA5 value: 1.0 means the same gust field over Switzerland.
    """
    arr = data[var].values.reshape(data.sizes["track_id"], -1)
    t = pd.to_datetime(data["footprint_central_time"].values)
    ids = data["track_id"].values
    rows = []

    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if abs((t[j] - t[i]).days) > max_days:
                continue
            s = np.fmax(arr[i], arr[j]) >= strong
            if s.sum():
                diff = np.abs(arr[i] - arr[j])[s]      
                identical = diff < 0.01               
                score = round(float(identical.mean()), 2) 
                rows.append({"track A": ids[i], "track B": ids[j], "central A": t[i], "central B": t[j], "identical strong cells": score})

    columns = ["track A", "track B", "central A", "central B", "identical strong cells"]

    return pd.DataFrame(rows, columns = columns).sort_values("identical strong cells", ascending = False)

def merge_groups(data, pairs, threshold = 0.5, var = "footprint"):
    """Merge tracks whose Swiss footprints share >= threshold of identical strong cells. Pairs are chained into groups (A~B and B~C -> {A, B, C}). Each group becomes one event: the earliest track, with the cell-wise maximum of all members' footprints.
    
    Parameters
    ----------
    data: xarray.core.dataset.Dataset
        The dataset containing the Swiss footprints of the tracks.

    pairs: pandas.core.frame.DataFrame
        The DataFrame containing pairs of tracks with their similarity scores, as returned by the find_duplicate_pairs function.

    threshold: float, optional
        The minimum similarity score required to consider two tracks as duplicates and merge them into a group.

    var: str, optional
        The variable name in the dataset that contains the Swiss footprints, such as "footprint".

    Returns
    -------
    merged: xarray.Dataset
        The dataset after merging duplicate tracks into groups, keeping the earliest track in each group and updating its footprint to the cell-wise maximum of all members' footprints.

    summary: pd.DataFrame
        A summary DataFrame listing the tracks that were kept and the tracks that were merged into them.

    drop: list
        A list of track IDs that were dropped (merged into other tracks) during the merging process.
    """
    parent = {}
 
    def find(x):
        """
        Find the root of the group that x belongs to, with path compression. This is a standard technique in union-find data structures to efficiently manage disjoint sets.

        Parameters
        ----------
        x: hashable
            The element for which to find the root of its group.

        Returns
        -------
        hashable
            The root of the group that x belongs to.
        """
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
 
    strong_pairs = pairs.loc[pairs["identical strong cells"] >= threshold, ["track A", "track B"]]

    for a, b in strong_pairs.itertuples(index = False):
        ra, rb = find(a), find(b) # find roots of the two tracks
        if ra != rb: # if they are not already in the same group, merge them
            parent[rb] = ra
 
    groups = {} # collect members of each group...

    for t in list(parent):
        groups.setdefault(find(t), []).append(t)
    groups = [sorted(m) for m in groups.values() if len(m) > 1] # ... and put each track under its root
 
    data = data.copy(deep = True)
    drop, summary = [], []

    for members in groups:
        sub = data.sel(track_id = members)
        keep = sub["track_id"].values[np.argmin(sub["footprint_central_time"].values)] # keep the earliest track
        data[var].loc[dict(track_id = keep)] = sub[var].max(dim = "track_id").values # its new footprint
        drop += [m for m in members if m != keep]
        summary.append({"kept": keep, "merged into it": [m for m in members if m != keep]})
 
    merged = data.sel(track_id =~ np.isin(data["track_id"].values, drop))

    return merged, pd.DataFrame(summary, columns = ["kept", "merged into it"]), drop

def create_hazard(storms, var, n_years):
    """
    Creates a Hazard object from the footprints of the tracks, with each track as an event and its footprint as the intensity.

    Parameters
    ----------
    storms: xarray.core.dataset.Dataset
        The dataset containing the Swiss footprints of the tracks.

    var: str
        The variable name in the dataset that contains the footprints ("footprint" or "decontaminated_footprint" in this case).

    n_years: int
        The number of years over which the events are distributed, used to calculate the frequency of each event. Every event gets the annual frequency 1 / n_years (number of years covered by the data, not number of storms).

    Returns
    -------
    Hazard: climada.hazard.base.Hazard
        A Hazard object with each track as an event, its footprint as the intensity, and the corresponding metadata (event name, date, frequency, etc.). The intensity is stored as a sparse matrix to save memory.
    """
    storms = storms.sortby("footprint_central_time") # orders events chronologically
    arr_storm = np.nan_to_num(storms[var].values, nan = 0.0) # reshape to 2D array (n_storms, n_cells) and replace NaN values (if any) with 0.0
    n = arr_storm.shape[0]
    lon2d, lat2d = np.meshgrid(storms["longitude"].values, storms["latitude"].values)

    times = pd.to_datetime(storms["footprint_central_time"].values)
    tracks = storms["track_id"].values
    event_name = [f"{t:%Y-%m-%d}_track{tid}" for t, tid in zip(times, tracks)]
    date = np.array([t.toordinal() for t in times])

    haz = Hazard(haz_type = "WS", units = "m/s", centroids = Centroids(lat = lat2d.ravel(), lon = lon2d.ravel()), intensity = sparse.csr_matrix(arr_storm.reshape(n, -1)), event_id = np.arange(1, n + 1),
                 event_name = event_name, date = date, orig = np.ones(n, dtype=bool),frequency = np.full(n, 1 / n_years))
    haz.check()

    return haz

def plot_hazard(ds, var, track_id, ax, shading = "nearest", vmin = 15, vmax = 45):
    """
    Plots the footprint of a given track on a map using Cartopy.

    Parameters
    ----------
    ds: xarray.core.dataset.Dataset
        The dataset containing the Swiss footprints of the tracks.

    var: str
        The variable name in the dataset that contains the footprints ("footprint" or "decontaminated_footprint" in this case).

    track_id: int
        The ID of the track to plot.

    ax: matplotlib.axes._subplots.AxesSubplot
        The axes on which to plot the footprint.

    shading: str, optional
        The shading method for the pcolormesh plot. Default is "nearest". Select "gouraud" for smoother shading.

    vmin: float, optional
        The minimum value for the color scale. Default is 15 m/s.

    vmax: float, optional
        The maximum value for the color scale. Default is 45 m/s.

    Returns
    -------
    m: cartopy.mpl.geocollection.GeoQuadMesh
        The QuadMesh object created by the pcolormesh plot, which can be used for further customization or adding a colorbar.
    """
    fp = ds[var].sel(track_id = track_id)
    m = ax.pcolormesh(fp.longitude, fp.latitude, fp, shading = shading, vmin = vmin, vmax = vmax, cmap = "viridis", transform = ccrs.PlateCarree())
    ax.add_feature(cfeature.BORDERS); 
    ax.add_feature(cfeature.LAKES)

    return m

def restrict_to_cantons(exp):
    """
    This function creates a new exposure object that only contains the LitPop points that are located in the 19 cantons of Switzerland that have a cantonal building insurer. 
    The function uses the Natural Earth shapefile for canton boundaries to determine which points to keep. Each point is assigned to the nearest canton, so points on borders are not lost.
    
    Parameters
    ----------
    exp: climada.entity.exposures.base.Exposures
        The original exposure object containing all LitPop points in Switzerland.

    Returns
    -------
    exp_kgv: climada.entity.exposures.base.Exposures
        A new exposure object that only contains the LitPop points located in the 19 cantons.
    """
    shp = shpreader.natural_earth(resolution = "10m", category = "cultural", name = "admin_1_states_provinces") # Browse NaturalEarthData.com to identify the valid arguments of that function
    cantons = gpd.read_file(shp).query("adm0_a3 == 'CHE'")[["name", "iso_3166_2", "geometry"]]

    pts = gpd.sjoin_nearest(exp.gdf.to_crs(2056), cantons.to_crs(2056), how="left") # Link each LitPop point to the nearest canton. We use the Swiss projected system (EPSG:2056)
    pts = pts[~pts.index.duplicated(keep="first")] # A point equidistant to two cantons
    keep = ~pts["iso_3166_2"].isin(["CH-GE", "CH-UR", "CH-SZ", "CH-TI", "CH-AI", "CH-VS", "CH-OW"]).values

    exp_kgv = exp.copy()
    exp_kgv.set_gdf(exp.gdf[keep].copy())
    
    return exp_kgv

def welker_transformed(impf, alpha = 1.0, delta = 0.0, impf_id = 1):
    """
    This function creates a new impact function MDR(v) that is a transformed version of the original Welker impact function, with the specified scaling and shifting applied, MDR(v) = alpha * MDR_Welker(v - delta).

    Parameters
    ----------
    impf: climada.entity.impact_funcs.storm_europe.ImpfStormEurope
        The original impact function to be transformed.

    alpha: float, optional
        The scaling factor for the damage at every gust. Default is 1.0 (no calibration).

    delta: float, optional
        The shift applied to the gust values in the impact function. Default is 0.0 (no shift).

    impf_id: int, optional
        The ID to assign to the new impact function. Default is 1.

    Returns
    -------
    impf: climada.entity.impact_funcs.storm_europe.ImpfStormEurope 
         A new impact function that is a transformed version of the original, with the specified scaling and shifting applied.
    """
    impf_copy = copy.deepcopy(impf) # Creates a deep copy of the original impact function to avoid modifying it directly
    impf_copy.id = impf_id
    impf_copy.intensity = impf_copy.intensity + delta # Shifting the damage function by some +\delta is the same as shifting all hazard gusts by −\delta
    impf_copy.mdd = np.clip(alpha * impf_copy.mdd, 0.0, 1.0) # Keep the damage values between 0 and 1
    impf_copy.name = f"Welker, alpha = {alpha:g}, delta = {delta:+g} m/s"
    impf_copy.check()

    return impf_copy

def welker_truncated(impf, v_trigger, impf_id = 1):
    """
    This function creates a new impact function MDR(v) that is a truncated version of the original Welker impact function, with all damage values below a specified gust threshold set to zero.
    
    Parameters
    ----------
    impf: climada.entity.impact_funcs.storm_europe.ImpfStormEurope
        The original impact function to be transformed.

    v_trigger: float
        The gust threshold below which all damage values are set to zero.

    impf_id: int, optional
        The ID to assign to the new impact function. Default is 1.

    Returns
    -------
    impf: climada.entity.impact_funcs.storm_europe.ImpfStormEurope
         A new impact function that is a truncated version of the original, with all damage values below the specified gust threshold set to zero.
    """
    impf_copy = copy.deepcopy(impf) # Creates a deep copy of the original impact function to avoid modifying it directly
    impf_copy.id = impf_id
    impf_copy.mdd = np.where(impf_copy.intensity >= v_trigger, impf_copy.mdd, 0.0)
    impf_copy.name = f"Welker, no damage below {v_trigger:g} m/s"
    impf_copy.check()

    return impf_copy

def event_losses(exp, haz, impfs):
    """
    Creates a DataFrame of losses for each storm and each impact function, as well as a Series of AALs for each impact function.

    Parameters
    ----------
    exp: climada.entity.exposures.base.Exposures
        The exposure object containing the LitPop points in Switzerland.

    haz: climada.hazard.base.Hazard
        The hazard object containing the footprints of the storms.

    impfs: dict
        A dictionary of impact functions to be applied to the exposure and hazard objects, with the keys as the names of the impact functions and the values as the corresponding impact function objects.

    Returns
    -------
    events: pandas.core.frame.DataFrame
        A DataFrame containing the losses for each storm and each impact function, with one row per storm and one column per impact function.

    series: pandas.core.series.Series
        A Series containing the AAL for each impact function, with the index as the names of the impact functions and the values as the corresponding AAL values.
    """
    exp = exp.copy() # Creates a copy of the exposure object to avoid modifying the original data
    exp.gdf["impf_WS"] = 1
    exp.assign_centroids(haz)
    events = pd.DataFrame({"event_name": haz.event_name, "date": [pd.Timestamp.fromordinal(int(d)).date() for d in haz.date]})

    aal = {} # Initialize an empty dictionary to store the Average Annual Loss (AAL) for each impact function
    for label, impf in impfs.items():
        imp = ImpactCalc(exp, ImpactFuncSet([impf]), haz).impact()
        events[label] = imp.at_event
        aal[label] = imp.aai_agg
    series = pd.Series(aal, name = "AAL")

    return events, series

def summary_table(events, aal, reference = "Welker", n_top = 3):
    """
    Creates a summary table of AALs and losses for the top n_top storms for each impact function, compared to a reference impact function.

    Parameters
    ----------
    events: pandas.core.frame.DataFrame
        A DataFrame containing the losses for each storm and each impact function, with one row per storm and one column per impact function.

    aal: pandas.core.series.Series
        A Series containing the AAL for each impact function, with the index as the names of the impact functions and the values as the corresponding AAL values.

    reference: str, optional
        The name of the reference impact function to which the losses of other impact functions will be compared. Default is "Welker".

    n_top: int, optional
        The number of top storms to include in the summary table. Default is 3.

    Returns
    -------
    table: pandas.core.frame.DataFrame
        A summary table containing the AAL for each impact function, the ratio of AAL to the reference impact function, and the losses for the top n_top storms for each impact function ompared to the reference impact function.
    """
    table = pd.DataFrame({"AAL (M)": aal / (10 ** 6), "AAL / " + reference: aal / aal[reference]})
    top = events.nlargest(n_top, reference)

    for rank, (_, row) in enumerate(top.iterrows(), start = 1):
        table[f"#{rank} {row['event_name']} / {reference}"] = (row[aal.index] / row[reference]).astype(float)

    return table

def ratios_top_storms(events, labels, reference = "Welker", n_top = 10):
    """
    Creates a summary table of loss ratios for the top n_top storms for each impact functions compared to a reference impact function.

    Parameters
    ----------
    events: pandas.core.frame.DataFrame
        A DataFrame containing the losses for each storm and each impact function, with one row per storm and one column per impact function.

    labels: list
        A list of impact function names for which to calculate the loss ratios.

    reference: str, optional
        The name of the reference impact function to which the losses of other impact functions will be compared. Default is "Welker".

    n_top: int, optional
        The number of top storms to include in the summary table. Default is 10.

    Returns
    -------
    table: pandas.core.frame.DataFrame
        A summary table containing the loss ratios for the top n_top storms of the reference impact function, with one row per storm and one column per impact function.
    """
    top = events.nlargest(n_top, reference).set_index("event_name")
    table = np.round(top[labels].div(top[reference], axis = 0), 2)

    return table