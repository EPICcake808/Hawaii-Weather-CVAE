"""ERA5 grid and the units used before normalization."""

import calendar
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights" / "hawaii.pt"
SIZE, BORDER, STEP = 80, 8, 3
VIEW = slice(BORDER, SIZE - BORDER)
LAT = np.arange(SIZE) * 0.25 + 10.5
LON = np.arange(SIZE) * 0.25 - 167
KEYS = ("u10", "v10", "t2m", "tcc", "tp3", "u700", "v700", "q850")
UNITS = ("m/s", "m/s", "K", "fraction", "mm per preceding 3h", "m/s", "m/s", "g/kg")
SCALES = np.array([0.01, 0.01, 0.01, 0.0001, 0.01, 0.01, 0.01, 0.002], dtype=np.float32)
OFFSETS = np.array([0, 0, 280, 0, 0, 0, 0, 0], dtype=np.float32)


def utc_hour(day):
    return int(np.datetime64(str(day), "h").astype("int64"))


def physical(packed):
    """Unpack the integer ERA5 channels. The channel axis is third from last."""
    return packed.astype(np.float32) * SCALES[:, None, None] + OFFSETS[:, None, None]


TRAIN_MONTHS = [(y, m) for y in (2022, 2023) for m in range(1, 13)]
BLOCKS = {
    "train": {date(y, m, 1).isoformat(): calendar.monthrange(y, m)[1] for y, m in TRAIN_MONTHS},
    "val": {date(2024, m, d).isoformat(): 7 for m in (2, 5, 8, 11) for d in (8, 18)},
}
