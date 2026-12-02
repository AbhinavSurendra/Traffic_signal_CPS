"""Readers for Caltrans PeMS Data Clearinghouse files.

Download by hand from https://pems.dot.ca.gov/ (free account). Caltrans
disallows scripted bulk downloads, so do not automate this step.

* "Station 5-Minute" files (``d07_text_station_5min_YYYY_MM_DD.txt.gz``):
  comma-separated, no header. The first 12 fields are fixed; then 5 fields
  per lane (samples, flow, avg occupancy, avg speed, observed).
* "Station Metadata" files (``d07_text_meta_YYYY_MM_DD.txt``): tab-separated
  with a header row (ID, Fwy, Dir, District, County, City, State_PM, Abs_PM,
  Latitude, Longitude, Length, Type, Lanes, Name, ...).

Field definitions follow the PeMS clearinghouse documentation: total flow is
vehicles per 5 minutes summed over lanes; average occupancy is a fraction in
[0, 1]; average speed is flow-weighted mph (often empty for single-loop stations).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

STATION_5MIN_FIELDS = [
    "timestamp", "station", "district", "freeway", "direction", "lane_type",
    "station_length_mi", "samples", "pct_observed", "total_flow", "avg_occupancy", "avg_speed",
]


def read_station_5min(path: str | Path, stations: list[int] | None = None) -> pd.DataFrame:
    """Read a Station 5-Minute file; keep only the 12 station-level fields."""
    df = pd.read_csv(path, header=None, usecols=range(12), names=STATION_5MIN_FIELDS,
                     compression="infer", low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%Y %H:%M:%S")
    if stations is not None:
        df = df[df["station"].isin(stations)]
    return df.reset_index(drop=True)


def read_station_meta(path: str | Path) -> pd.DataFrame:
    meta = pd.read_csv(path, sep="\t")
    meta.columns = [c.strip() for c in meta.columns]
    return meta


def mainline_stations(meta: pd.DataFrame, freeway: int, direction: str,
                      abs_pm_range: tuple[float, float]) -> pd.DataFrame:
    """Mainline (Type == 'ML') stations on one freeway direction, sorted downstream.

    Postmiles increase northbound/eastbound; for S/W directions downstream means
    decreasing postmile, so the sort order flips.
    """
    m = meta[(meta["Fwy"] == freeway) & (meta["Dir"] == direction) & (meta["Type"] == "ML")]
    m = m[(m["Abs_PM"] >= abs_pm_range[0]) & (m["Abs_PM"] <= abs_pm_range[1])]
    return m.sort_values("Abs_PM", ascending=direction in ("N", "E")).reset_index(drop=True)
