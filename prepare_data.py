"""Download the 2022–23 training months and eight 2024 validation weeks from ERA5."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from weather.grid import (
    BLOCKS,
    DATA,
    KEYS,
    LAT,
    LON,
    OFFSETS,
    SCALES,
    SIZE,
    UNITS,
    utc_hour,
)

SNAPSHOT = "VKGPX45BPEQJMVZZXZEG"
SOURCES = (
    ("u10", None, "m s**-1"),
    ("v10", None, "m s**-1"),
    ("t2m", None, "K"),
    ("tcc", None, "(0 - 1)"),
    ("tp", None, "m"),
    ("u", 700, "m s**-1"),
    ("v", 700, "m s**-1"),
    ("q", 850, "kg kg**-1"),
)


def quantize(values, channel):
    key = KEYS[channel]
    if not np.isfinite(values).all():
        raise ValueError(f"Missing values in {key}")
    if key == "tcc":
        if values.min() < -0.003 or values.max() > 1.003:
            raise ValueError("Cloud fraction outside ERA5 range")
        values = values.clip(0, 1)
    if key in ("tp3", "q850"):
        if values.min() < -0.005:
            raise ValueError(f"Negative {key} outside rounding tolerance")
        values = np.maximum(values, 0)
    packed = np.rint((values - OFFSETS[channel]) / SCALES[channel])
    bounds = np.iinfo(np.int16)
    if packed.min() < bounds.min or packed.max() > bounds.max:
        raise ValueError(f"{key} exceeds the storage range")
    return packed.astype(np.int16)


def coordinates(group):
    lat = group["latitude"][:]
    lon = (group["longitude"][:] + 180) % 360 - 180
    time_axis = group["valid_time"]
    times = time_axis[:]
    if not (time_axis.attrs["units"].startswith("hours since") and np.all(np.diff(times) == 1)):
        raise ValueError("Unexpected source time convention")
    origin = utc_hour(time_axis.attrs["units"].split("since ")[1].split(" ")[0]) + int(times[0])
    iy = np.flatnonzero((lat >= LAT[0]) & (lat <= LAT[-1]))
    ix = np.flatnonzero((lon >= LON[0]) & (lon <= LON[-1]))
    if (
        not np.array_equal(lat[iy][::-1], LAT)
        or not np.array_equal(lon[ix], LON)
        or not np.all(np.diff(iy) == 1)
        or not np.all(np.diff(ix) == 1)
    ):
        raise ValueError("Unexpected source grid")
    return slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1), origin


def extract_variable(array, vertical, axis, hours, is_rain, factor):
    y, x, origin = axis
    wanted = hours - origin
    size = array.chunks[0]
    shifts = (-2, -1, 0) if is_rain else (0,)
    stride = 1 if is_rain else 3
    result = np.zeros((len(hours), SIZE, SIZE), dtype="float32")
    counts = np.zeros(len(hours), dtype="int8")
    for chunk in np.unique(np.concatenate([(wanted + k) // size for k in shifts])):
        lo, hi = chunk * size, min((chunk + 1) * size, array.shape[0])
        cases = [np.flatnonzero((wanted + k >= lo) & (wanted + k < hi)) for k in shifts]
        low = min(
            int((wanted[ii] + k).min()) for ii, k in zip(cases, shifts, strict=True) if len(ii)
        )
        high = max(
            int((wanted[ii] + k).max()) for ii, k in zip(cases, shifts, strict=True) if len(ii)
        )
        index = (slice(low, high + 1, stride), *vertical, y, x)
        for retry in range(5):
            try:
                slab = np.asarray(array[index])[:, ::-1, :]
                break
            except Exception:
                if retry == 4:
                    raise
                time.sleep(8 * 2**retry)
        for ii, k in zip(cases, shifts, strict=True):
            pos = wanted[ii] + k - low
            if np.any(pos % stride):
                raise ValueError("Inconsistent time sampling")
            result[ii] += slab[pos // stride] * factor
            counts[ii] += 1
    if np.any(counts != len(shifts)):
        raise ValueError("Missing hours or duplicate rainfall increments")
    return result


def download_fields(files, hours):
    import icechunk
    import zarr

    storage = icechunk.s3_storage(
        bucket="earthmover-icechunk-era5",
        prefix="icechunkV2",
        region="us-east-1",
        anonymous=True,
    )
    session = icechunk.Repository.open(storage).readonly_session(snapshot_id=SNAPSHOT)
    root = zarr.open_group(session.store, mode="r")
    groups = (root["single/temporal"], root["pressure/temporal"])
    axes = [coordinates(g) for g in groups]
    levels = groups[1]["pressure_level"][:]
    for j, (variable, level, unit) in enumerate(SOURCES):
        dest = files[j]
        if dest.is_file():
            continue
        layer = int(level is not None)
        a = groups[layer][variable]
        vertical = () if level is None else (int(np.flatnonzero(levels == level).item()),)
        source_unit = a.attrs["units"]
        allowed = {unit, unit.replace("**", "")}
        if variable == "tcc":
            allowed.update(("1", "0-1"))
        if source_unit not in allowed:
            raise ValueError(f"Unexpected units for {variable}: {source_unit}")
        print("Extracting", KEYS[j], flush=True)
        values = extract_variable(
            a,
            vertical,
            axes[layer],
            hours,
            variable == "tp",
            1000 if variable in ("tp", "q") else 1,
        )
        temp = dest.with_suffix(".part")
        with temp.open("wb") as f:
            np.save(f, quantize(values, j), allow_pickle=False)
        temp.replace(dest)


def prepare(out, cache):
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    ordered = sorted((d, n) for group in BLOCKS.values() for d, n in group.items())
    hours = np.concatenate([utc_hour(d) + 3 * np.arange(n * 8) for d, n in ordered])
    shape = (len(hours), SIZE, SIZE)
    stamp = hashlib.sha256(hours.tobytes()).hexdigest()[:16]
    files = [cache / f"{SNAPSHOT}_{stamp}_{key}.npy" for key in KEYS]
    if any(not file.exists() for file in files):
        download_fields(files, hours)
    arrays = [np.load(f, mmap_mode="r") for f in files]
    if any(a.shape != shape or a.dtype != np.int16 for a in arrays):
        raise ValueError("Invalid cached dimensions")
    hashes = {}
    offset = 0
    for tag, days in ordered:
        period = slice(offset, offset + days * 8)
        a = np.stack([v[period] for v in arrays], 1)
        delta = a.copy()
        delta[..., 1:] = a[..., 1:] - a[..., :-1]
        dest = out / f"{tag}.npz"
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, hour=hours[period], row_deltas=delta)
        tmp.replace(dest)
        hashes[tag] = hashlib.sha256(dest.read_bytes()).hexdigest()
        offset += days * 8
    info = {
        "version": 1,
        "encoding": "int16 row-wise longitude differences, cumulative sum in int16",
        "grid": {
            "south": 10.5,
            "west": -167,
            "size": 80,
            "center_border": 8,
            "step_degrees": 0.25,
        },
        "channels": list(KEYS),
        "units": list(UNITS),
        "scale": SCALES.tolist(),
        "offset": OFFSETS.tolist(),
        "splits": BLOCKS,
        "sha256": hashes,
        "source": {
            "name": "Copernicus ERA5 via Earthmover public Icechunk ERA5",
            "snapshot": SNAPSHOT,
            "surface_doi": "10.24381/cds.adbb2d47",
            "pressure_doi": "10.24381/cds.bd0915c6",
            "uri": "s3://earthmover-icechunk-era5/icechunkV2",
        },
    }
    temporary = out / "manifest.json.tmp"
    temporary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    temporary.replace(out / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "regional")
    p.add_argument("--cache", type=Path, default=DATA / "cache")
    args = p.parse_args()
    prepare(args.out, args.cache)
