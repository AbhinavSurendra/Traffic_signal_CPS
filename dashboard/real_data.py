"""Real signal + loop-detector data from one fully actuated four-leg intersection in Zurich.

Source: Genser, Makridis, Yang, Ambühl, Menendez, Kouvelas, "A traffic signal and loop detector dataset of an urban
intersection regulated by a fully actuated signal control system", Data in Brief 48 (2023) 109117,
doi:10.1016/j.dib.2023.109117. Data: ETH Research Collection, doi:10.3929/ethz-b-000556642
(license: In Copyright – Non-Commercial Use Permitted). The raw data is downloaded on demand into data/external/
and is never committed; only derived benchmark summaries are.

What we extract (1 s resolution, 2019-01-01 .. 2019-02-28, local time):
  * the real controller's two conflicting movement groups, East–West (sg1, sg4, sg5) and North–South (sg2, sg6),
    which are never green together once the dataset's status code 8 is excluded;
  * arrivals from the loop detectors that sit upstream of the stop line (rising edges = vehicles):
    East approach D5 (43 m) for the E–W group, North D4 (18 m) + South D7 (15 m) for the N–S group.
The West approach has no detector, so E–W demand is a lower bound; trams, bikes and turning movements are not modeled.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "zurich"
URL = "https://www.research-collection.ethz.ch/bitstreams/611d6186-2b01-4bc2-94ef-9ea414581a27/download"
SHA256 = "eeb5a142cd40f4a11631f47e2ff0a53aba996414667c61cdd558e37941955221"
ZIP = DATA / "Traffic_Signal_Control_Dataset.zip"
DERIVED = DATA / "derived_v1.npz"
CITATION = ("Genser et al., Data in Brief 48 (2023) 109117, doi:10.1016/j.dib.2023.109117; "
            "data doi:10.3929/ethz-b-000556642 (non-commercial use)")
FREE_SPEED, ROAD_LEN = 15.0, 150.0
DETECTOR_DIST = {"d5": 43.0, "d4": 18.0, "d7": 15.0}


def _download():
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = ZIP.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
        tmp.unlink()
        raise RuntimeError("Downloaded file does not match the expected SHA-256; refusing to use it.")
    tmp.rename(ZIP)


def ensure_derived() -> Path:
    """Download (once, hash-checked) and reduce the raw CSVs to compact per-second arrays."""
    if DERIVED.exists():
        return DERIVED
    import pandas as pd
    if not ZIP.exists():
        _download()
    elif hashlib.sha256(ZIP.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("Cached zip does not match the expected SHA-256.")
    cols = ["time", "sg1", "sg2", "sg4", "sg5", "sg6", "d4", "d5", "d7"]
    parts = []
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".csv"))
        for name in names:
            df = pd.read_csv(z.open(name), usecols=cols, parse_dates=["time"])
            t = df["time"].to_numpy("datetime64[s]").astype(np.int64)
            ok = (df[["sg1", "sg2", "sg4", "sg5", "sg6"]] != 8).all(axis=1).to_numpy()  # 8 = non-operating status code
            ew = ok & ((df.sg1 == 1) | (df.sg4 == 1) | (df.sg5 == 1)).to_numpy()
            ns = ok & ((df.sg2 == 1) | (df.sg6 == 1)).to_numpy()
            edge = {d: ((df[d] > 0) & (df[d].shift(1, fill_value=0) <= 0)).to_numpy().astype(np.uint8)
                    for d in ("d4", "d5", "d7")}
            parts.append(dict(t=t, ok=ok, ew=ew, ns=ns, **edge))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(out["t"], kind="stable")
    np.savez_compressed(DERIVED, **{k: v[order] for k, v in out.items()})
    return DERIVED


class RealData:
    def __init__(self):
        z = np.load(ensure_derived())
        self.t, self.ok, self.ew, self.ns = z["t"], z["ok"], z["ew"], z["ns"]
        self.d = {k: z[k] for k in ("d4", "d5", "d7")}
        self.index = {int(s): i for i, s in enumerate(self.t)}

    def days(self):
        d = (self.t.astype("datetime64[s]").astype("datetime64[D]"))
        return sorted(set(d.tolist()))

    def window(self, start: str, duration: int, history: int = 60):
        """Contiguous, non-flashing window starting at 'YYYY-MM-DD HH:MM:SS'.

        Returns exogenous per-second arrivals (A = E–W group, B = N–S group, shifted so a vehicle reaches the
        detector location at the logged time under free flow), the real plan's served approach per second
        (0 = E–W, 1 = N–S, -1 = neither/clearing), and 'history' seconds of past arrivals for a causal rate estimate.
        """
        t0 = int(np.datetime64(start, "s").astype(np.int64))
        a = self.index.get(t0 - history)
        if a is None or self.index.get(t0 + duration + 15) is None:
            raise ValueError("window outside the data")
        lo, hi = a, self.index[t0 + duration + 15] + 1
        seg = slice(lo, hi)
        if (self.t[hi - 1] - self.t[lo]) != hi - 1 - lo:
            raise ValueError("gap in the data")
        if not self.ok[seg].all():
            raise ValueError("window contains the controller's non-operating (status 8) mode")
        sh = {k: int(round((ROAD_LEN - dist) / FREE_SPEED)) for k, dist in DETECTOR_DIST.items()}
        n = duration + history
        arr = np.zeros((n, 2))
        for i in range(n):
            arr[i, 0] = self.d["d5"][lo + i + sh["d5"]]
            arr[i, 1] = self.d["d4"][lo + i + sh["d4"]] + self.d["d7"][lo + i + sh["d7"]]
        served = np.full(duration, -1, dtype=int)
        ew, ns = self.ew[lo + history: lo + history + duration], self.ns[lo + history: lo + history + duration]
        served[ew] = 0
        served[ns] = 1
        return dict(arrivals=arr[history:], history=arr[:history], served=served, start=start)

    def valid_starts(self, duration: int, hour_starts=(7, 12, 17), weekdays_only=True):
        """All dates for which a window beginning at one of the given hours is usable."""
        out = []
        for day in self.days():
            if weekdays_only and np.datetime64(day, "D").astype(object).weekday() >= 5:
                continue
            for h in hour_starts:
                s = f"{day} {h:02d}:00:00"
                try:
                    self.window(s, duration)
                    out.append(s)
                except ValueError:
                    pass
        return out


def scale_arrivals(arr: np.ndarray, scale: float) -> np.ndarray:
    """Deterministic demand scaling by error diffusion (keeps integer counts and the time pattern)."""
    if scale == 1.0:
        return arr
    cum = np.cumsum(arr, axis=0) * scale
    out = np.diff(np.concatenate([np.zeros((1, arr.shape[1])), np.floor(cum + 0.5)]), axis=0)
    return out
