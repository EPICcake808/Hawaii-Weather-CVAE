"""Compare the generator, the original CVAE and persistence on eight ERA5 weeks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from weather.forecast import Generator
from weather.grid import DATA, SCALES, VIEW, WEIGHTS, physical, utc_hour

MEMBERS = 8
HEAVY_MM = 10.0


def validation_pairs():
    """Return the same ordered pairs used for the GPU comparison."""
    folder = DATA / "validation"
    checksums = json.loads((folder / "checksums.json").read_text())
    for name, sha in sorted(checksums.items()):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {name}")
        with np.load(path, allow_pickle=False) as z:
            hours = z["opening_hour"]
            timeline = z["rain_hour"]
            opening = np.cumsum(z["opening_deltas"], axis=-1, dtype=np.int16)
            rain = np.cumsum(z["rain_deltas"], axis=-1, dtype=np.int16)
        expected = utc_hour(path.stem) + 3 * np.arange(56)
        if not np.array_equal(timeline, expected) or not np.array_equal(hours, timeline[4:-8:2]):
            raise ValueError(f"Unexpected times in {name}")
        index = np.searchsorted(timeline, hours)
        if not np.array_equal(opening[:, 4, VIEW, VIEW], rain[index]):
            raise ValueError(f"Starting rainfall disagrees with the time series in {name}")
        # The verifying maps are only used to score the generated day.
        start = (rain[index - 1].astype(np.float32) + rain[index]) * SCALES[4]
        final = (
            rain[index + 7].astype(np.float32) * SCALES[4]
            + rain[index + 8].astype(np.float32) * SCALES[4]
        )
        for i in range(0, len(hours), 2):
            pair = slice(i, i + 2)
            yield hours[pair], physical(opening[pair]), start[pair], final[pair]


def final_rain(generator, fields, hours, seed, variant):
    forecast = generator.start(fields, hours, members=MEMBERS, seed=seed, variant=variant)
    for _ in range(6):
        forecast.advance()
    rain = forecast.advance()[:, :, 4, VIEW, VIEW] + forecast.advance()[:, :, 4, VIEW, VIEW]
    return rain.cpu().numpy()


def score(name, hour, starting, observed, forecasts):
    """A hit means that at least one heavy-rain cell overlaps the reference."""
    if not np.isfinite(forecasts).all():
        raise ValueError(f"Invalid rain in {name} at hour {hour}")
    initial = int((starting >= HEAVY_MM).sum())
    target = observed >= HEAVY_MM
    wet = forecasts >= HEAVY_MM
    hits = (wet & target).any(axis=(1, 2))
    return {
        "model": name,
        "utc_hour": int(hour),
        "initial_cells": initial,
        "observed_cells": int(target.sum()),
        "forecast_cells": float(wet.sum(axis=(1, 2)).mean()),
        "first_hit": int(hits[0]),
        "any_hit": int(hits.any()),
        "first_mae_mm": float(np.mean(np.abs(forecasts[0] - observed))),
        "brier": float(np.square(wet.mean(axis=0) - target).mean()),
    }


def summarize(rows):
    forming = [r for r in rows if r["initial_cells"] <= 2 and r["observed_cells"] >= 8]
    quiet = [r for r in rows if r["initial_cells"] <= 2 and r["observed_cells"] == 0]
    ongoing = [r for r in rows if r["initial_cells"] >= 8 and r["observed_cells"] >= 8]
    return {
        "model": rows[0]["model"],
        "starts": len(rows),
        "developing": len(forming),
        "first_hits": sum(r["first_hit"] for r in forming),
        "any_hits": sum(r["any_hit"] for r in forming),
        "quiet": len(quiet),
        "quiet_false_cells": np.mean([r["forecast_cells"] for r in quiet]),
        "ongoing": len(ongoing),
        "ongoing_size_mae": np.mean(
            [abs(r["forecast_cells"] - r["observed_cells"]) for r in ongoing]
        ),
        "first_mae_mm": np.mean([r["first_mae_mm"] for r in rows]),
        "brier": np.mean([r["brier"] for r in rows]),
    }


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or a device like cuda:1")
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    generator = Generator.load(args.checkpoint, args.device)
    results = {"persistence": [], "base": [], "full": []}
    print(f"Evaluating 176 starting maps on {generator.device}.", flush=True)
    for j, (hours, fields, starting, truth) in enumerate(validation_pairs()):
        # Use the same latent draws for both models. The baseline repeats the
        # opening three-hour rain rate twice to cover the final six hours.
        seed = 43189 + 2 * j
        for name, rows in results.items():
            if name == "persistence":
                predictions = 2 * fields[None, :, 4, VIEW, VIEW]
            else:
                predictions = final_rain(generator, fields, hours, seed, name)
            for i, hour in enumerate(hours):
                rows.append(score(name, hour, starting[i], truth[i], predictions[:, i]))
        if (j + 1) % 11 == 0:
            print(f"{2 * (j + 1)}/176 starts", flush=True)

    if len(results["full"]) != 176:
        raise ValueError("The validation set is incomplete.")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = [summarize(rows) for rows in results.values()]
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "cases.csv", [row for rows in results.values() for row in rows])
    for r in summary:
        print(
            f"{r['model']:<12} first hit {r['first_hits']}/{r['developing']}, "
            f"any hit {r['any_hits']}/{r['developing']}, "
            f"quiet false area {r['quiet_false_cells']:.2f} cells, "
            f"single-draw MAE {r['first_mae_mm']:.3f} mm"
        )
    print(f"Detailed results in {args.out}")


if __name__ == "__main__":
    main()
