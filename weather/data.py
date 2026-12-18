"""Contiguous three-hour sequences for CVAE training and model selection."""

import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from .grid import BLOCKS, DATA, KEYS, OFFSETS, SCALES, SIZE, VIEW, physical, utc_hour


def load_split(directory, split, smoke):
    if split not in BLOCKS:
        raise ValueError("Unknown training split")
    if smoke:
        path = DATA / ("train_sample.npz" if split == "train" else "example.npz")
        with np.load(path, allow_pickle=False) as f:
            return np.cumsum(f["row_deltas"], axis=-1, dtype=np.int16), f["hour"]

    directory = Path(directory)
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest}. Run python prepare_data.py or use --data with the restored regional_data folder."
        )
    info = json.loads(manifest.read_text(encoding="utf8"))
    if (
        info["splits"][split] != BLOCKS[split]
        or tuple(info["channels"]) != KEYS
        or not np.array_equal(np.array(info["scale"], dtype=np.float32), SCALES)
        or not np.array_equal(np.array(info["offset"], dtype=np.float32), OFFSETS)
    ):
        raise ValueError(f"Unexpected ERA5 split or units in {manifest}")

    count = sum(BLOCKS[split].values()) * 8
    maps = np.empty((count, 8, SIZE, SIZE), dtype=np.int16)
    hours = np.empty(count, dtype=np.int64)
    start = 0
    for day, days in sorted(BLOCKS[split].items()):
        path = directory / (day + ".npz")
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != info["sha256"][day]:
                raise ValueError(f"Checksum mismatch for {path}")
        end = start + 8 * days
        with np.load(path, allow_pickle=False) as f:
            expected = utc_hour(day) + np.arange(days * 8) * 3
            if not np.array_equal(f["hour"], expected):
                raise ValueError(f"Missing or out-of-order times in {path}")
            packed = f["row_deltas"]
            if packed.shape != maps[start:end].shape or packed.dtype != np.int16:
                raise ValueError(f"Unexpected grid or encoding in {path}")
            np.cumsum(packed, axis=-1, dtype=np.int16, out=maps[start:end])
            hours[start:end] = f["hour"]
        start = end
    return maps, hours


class Episodes:
    def __init__(self, directory, split, smoke=False):
        self.split = split
        self.maps, self.hour = load_split(directory, split, smoke)
        cuts = np.r_[0, np.flatnonzero(np.diff(self.hour) != 3) + 1, len(self.hour)]
        self.starts = []
        self.active = []
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            if split == "train":
                # Three history frames and eight future steps must fit within the block.
                self.starts.extend(range(lo + 3, hi - 8))
            else:
                self.starts.extend(range(lo if smoke else lo + 4, hi - 8, 2))
        self.starts = np.array(self.starts, dtype=np.int64)
        if not self.starts.size:
            raise ValueError("At least one complete forecast window is required.")
        if split == "train":
            rain = self.maps[:, 4, VIEW, VIEW].astype(np.int32)
            area = np.zeros(len(rain))
            area[1:] = ((rain[:-1] + rain[1:]) >= 1000).sum((-2, -1))
            strength = np.max(area[self.starts[:, None] + np.arange(9)], axis=1)
            self.active = self.starts[(strength > 0) & (strength >= np.quantile(strength, 0.75))]

    def selection_cases(self):
        # A fixed subset of each week keeps the per-epoch check inexpensive.
        hours = self.hour[self.starts]
        groups = np.split(self.starts, np.flatnonzero(np.diff(hours) > 6) + 1)
        cases = []
        for group in groups:
            indices = np.linspace(0, len(group) - 1, min(4, len(group))).round().astype(int)
            cases.extend(group[indices])
        return np.asarray(cases)

    def stats(self):
        if self.split != "train":
            raise ValueError("Normalization must be fitted on training observations")
        sums = np.zeros(8)
        squares = np.zeros(8)
        n = 0
        for i in range(0, len(self.maps), 12):
            a = physical(self.maps[i : i + 12])
            a[:, 4] = np.log1p(a[:, 4])
            sums += a.sum((0, 2, 3), dtype="float64")
            squares += np.square(a).sum((0, 2, 3), dtype="float64")
            n += len(a) * SIZE * SIZE
        mean = sums / n
        std = np.sqrt(np.maximum(squares / n - mean**2, 1e-6))
        return {"mean": mean.tolist(), "std": std.tolist()}

    def sample_training(self, rng, batch, active_fraction):
        cases = rng.choice(self.starts, batch)
        mask = rng.random(batch) < active_fraction
        if len(self.active):
            cases[mask] = rng.choice(self.active, size=mask.sum())
        return cases

    def batch(self, starts, lo, hi, device):
        indices = np.asarray(starts)[:, None] + np.arange(lo, hi + 1)
        return torch.from_numpy(self.maps[indices]).to(device), torch.as_tensor(
            self.hour[starts], device=device
        )
