"""Run the fixed CPU comparison on four ERA5 weeks set aside in 2025.

Run python test_2025/run.py from the repository root to reproduce Table 6.
The input data, parameters and metric definitions match the report.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluate import MEMBERS, final_rain, score, summarize, write_csv
from weather.forecast import Generator
from weather.grid import SCALES, VIEW, WEIGHTS, physical, utc_hour

MODEL_HASH = "8243c3ecd5e965c1e9e5da5b8cdcf16915c7cb95811295b49906e6402165f0c8"
WEEKS = ("2025-02-08", "2025-05-08", "2025-08-08", "2025-11-08")


def read_weeks():
    folder = HERE / "data"
    hashes = json.loads((folder / "checksums.json").read_text())
    for day in WEEKS:
        path = folder / f"{day}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[day]:
            raise ValueError(f"Wrong archive for {day}")
        with np.load(path, allow_pickle=False) as data:
            hours = data["hour"]
            rows = data["row_deltas"]
        if rows.shape != (56, 8, 80, 80) or rows.dtype != np.int16:
            raise ValueError(f"Unexpected grid for {day}")
        if not np.array_equal(hours, utc_hour(day) + 3 * np.arange(56)):
            raise ValueError(f"Unexpected time stamps for {day}")
        yield hours, np.cumsum(rows, axis=-1, dtype=np.int16)


def test_pairs():
    for hours, maps in read_weeks():
        # Use the same 22 six-hourly starts per week as the 2019 comparison.
        starts = np.arange(4, len(hours) - 8, 2)
        rain = maps[:, 4, VIEW, VIEW].astype(np.float32)
        for offset in range(0, len(starts), 2):
            ids = starts[offset : offset + 2]
            initial = (rain[ids - 1] + rain[ids]) * SCALES[4]
            observed = rain[ids + 7] * SCALES[4] + rain[ids + 8] * SCALES[4]
            yield hours[ids], physical(maps[ids]), initial, observed


def evaluate_pair(generator, pair, seed):
    hours, fields, initial, observed = pair
    for variant in ("persistence", "base", "full"):
        if variant == "persistence":
            rain = 2 * fields[None, :, 4, VIEW, VIEW]
        else:
            rain = final_rain(generator, fields, hours, seed, variant)
        for index, hour in enumerate(hours):
            yield score(variant, hour, initial[index], observed[index], rain[:, index])


def main():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != MODEL_HASH or MEMBERS != 8:
        raise ValueError("Use the original model and eight-member evaluation from commit 95bb95c.")
    torch.set_num_threads(1)
    generator = Generator.load(WEIGHTS, "cpu")
    rows = {"persistence": [], "base": [], "full": []}
    for j, pair in enumerate(test_pairs()):
        for result in evaluate_pair(generator, pair, seed=43189 + 2 * j):
            rows[result["model"]].append(result)
        if (j + 1) % 11 == 0:
            print(f"Scored {2 * (j + 1)} of 88 starts.", flush=True)
    for records in rows.values():
        if len(records) != 88 or len({r["utc_hour"] for r in records}) != 88:
            raise ValueError("Incomplete test results.")
    out = HERE / "rerun"
    out.mkdir(exist_ok=True)
    summaries = [summarize(records) for records in rows.values()]
    write_csv(out / "cases.csv", [row for records in rows.values() for row in records])
    write_csv(out / "summary.csv", summaries)
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
