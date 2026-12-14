"""Time-ordered click features and sample acquisition."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

CATS = ["app", "device", "os", "channel"]
URL = ("https://raw.githubusercontent.com/yash110595/TalkingData-Adtracking-Fraud-Detection/"
       "fb762caf99565f8cd09f6cd27897be5fcd14a7e2/train_sample.csv")
SHA = "4002317e4162b3c27e4b40f604afd9f7b6f1c91e97674114279c3409a8a05b2a"


def load():
    path = Path("train_sample.csv")
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read(5_000_000)
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected sample download")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the documented train_sample.csv checksum")
    types = dict.fromkeys(CATS, "uint16")
    types.update(ip="uint32", is_attributed="uint8")
    df = pd.read_csv(path, dtype=types, usecols=[*types, "click_time"],
                     parse_dates=["click_time"])
    return df.sort_values("click_time", kind="stable", ignore_index=True)


def features(df):
    t = df.click_time
    if not t.is_monotonic_increasing:
        raise ValueError("Sort by click time first")
    ip = df.groupby("ip", sort=False)
    gap = ip.click_time.diff().dt.total_seconds()
    angle = (t.dt.hour + t.dt.minute / 60) * np.pi / 12
    out = pd.DataFrame(dict(hour_sin=np.sin(angle), hour_cos=np.cos(angle),
                            weekday=t.dt.dayofweek, first=gap.isna(),
                            interval=np.log1p(gap.fillna(0)),
                            ip_count=np.log1p(ip.cumcount())))
    for key in ["ip", "app", "os"]:
        prior = df.groupby([key, "device"], sort=False).cumcount()
        out[key + "_device"] = np.log1p(prior)
    return out.astype("float32")


def split(df):
    # Assign all ties to the later partition.
    return [int(df.click_time.searchsorted(df.click_time.iloc[int(len(df)*p)]))
            for p in (.7, .8)]
