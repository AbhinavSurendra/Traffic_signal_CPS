# Data

`raw/` and `processed/` are git-ignored. Keep a note here of exactly what was downloaded.

## Caltrans PeMS (https://pems.dot.ca.gov/)

1. Create a free account. Use **Data Clearinghouse**.
2. District 7 (Los Angeles). Download by hand: Caltrans disallows scripted bulk downloads.
   * **Station 5-Minute** files for the chosen weekdays (`d07_text_station_5min_YYYY_MM_DD.txt.gz`)
   * **Station Metadata** for a matching date (`d07_text_meta_YYYY_MM_DD.txt`)
3. Put them in `data/raw/pems/` unchanged.
4. Load with `srm.pems.read_station_5min` and `srm.pems.read_station_meta`; pick mainline
   stations with `srm.pems.mainline_stations`.

Choosing a stretch: 4–8 miles, at least two **metered** on-ramps with ramp detectors, a recurrent
bottleneck, and good detector health (% observed). I-210 East near Pasadena is a common choice in
the formal-methods traffic literature; confirm meters and detector health in PeMS before committing.

## Download log

| Date downloaded | File | Who | Notes |
|---|---|---|---|
| | | | |
