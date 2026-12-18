"""Generate two possible days from a single ERA5 map and plot six-hour rainfall."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from weather.forecast import Generator
from weather.grid import DATA, KEYS, LAT, LON, STEP, UNITS, VIEW, WEIGHTS, physical


def read_maps(path):
    with np.load(path, allow_pickle=False) as record:
        hours = np.atleast_1d(record["hour"])
        if "fields" in record:
            maps = record["fields"].astype(np.float32)
            if maps.ndim == 3:
                maps = maps[None]
        else:
            packed = np.cumsum(record["row_deltas"], axis=-1, dtype=np.int16)
            maps = physical(packed)
    if maps.shape != (len(hours), 8, 80, 80) or len(hours) == 0:
        raise ValueError("Supply one or more 8 × 80 × 80 maps and their UTC hours.")
    if (
        not np.isfinite(maps).all()
        or not np.isfinite(hours).all()
        or not np.all(hours == hours.astype(np.int64))
    ):
        raise ValueError("Use finite fields and integer UTC hours.")
    if not np.all(np.diff(hours) == STEP):
        raise ValueError("Successive maps must be three hours apart.")
    return hours.astype(np.int64), maps


def six_hour_rain(day):
    """Each model step gives just the rain that fell over the last three hours."""
    rain = day[:, 4, VIEW, VIEW]
    return rain[::2] + rain[1::2]


def plot_rain(columns, hour, output):
    coast = json.loads((DATA / "coastlines.json").read_text())
    lon, lat = LON[VIEW], LAT[VIEW]
    extent = [lon[0] - 0.125, lon[-1] + 0.125, lat[0] - 0.125, lat[-1] + 0.125]
    palette = ListedColormap(
        [
            "#f1f5f6",
            "#cee7ef",
            "#8ecad8",
            "#45a5b7",
            "#19688a",
            "#3b427d",
            "#ad486e",
            "#dc5c34",
            "#f6a83b",
        ]
    )
    cutoffs = [0, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 80]
    scale = BoundaryNorm(cutoffs, palette.N, clip=True)
    fig = Figure(figsize=(2.9 * len(columns) + 0.7, 11.7), facecolor="white")
    axes = fig.subplots(4, len(columns), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.894, bottom=0.018, wspace=0.055, hspace=0.055)
    start = datetime.fromtimestamp(int(hour) * 3600, tz=UTC)
    fig.text(
        0.08, 0.976, "Six-hour rainfall near Hawaiʻi", fontsize=16, weight="bold", color="#172b38"
    )
    fig.text(
        0.08, 0.953, f"Starting map   {start:%d %b %Y, %H:%M UTC}", fontsize=10, color="#415868"
    )
    for col, (label, rain) in enumerate(columns):
        axes[0, col].set_title(label, fontsize=11, color="#172b38", pad=7)
        for row, field in enumerate(rain):
            ax = axes[row, col]
            image = ax.imshow(
                field,
                cmap=palette,
                norm=scale,
                origin="lower",
                extent=extent,
                interpolation="nearest",
            )
            for outline in coast:
                x, y = zip(*outline, strict=True)
                ax.plot(x, y, color="white", lw=1.7)
                ax.plot(x, y, color="#23333b", lw=0.75)
            ax.set(xlim=extent[:2], ylim=extent[2:], xticks=[], yticks=[])
            for edge in ax.spines.values():
                edge.set_color("#bdcfd5")
            if col == 0:
                ax.set_ylabel(
                    f"+{6 * (row + 1)} h",
                    rotation=0,
                    labelpad=24,
                    va="center",
                    fontsize=10,
                    color="#203544",
                )
    colorbar = fig.colorbar(
        image,
        cax=fig.add_axes([0.545, 0.956, 0.41, 0.012]),
        orientation="horizontal",
        ticks=cutoffs,
    )
    colorbar.ax.tick_params(length=2, labelsize=8)
    colorbar.ax.set_xticklabels(["0", "0.1", "0.5", "1", "2", "5", "10", "20", "40", "80+"])
    colorbar.outline.set_visible(False)
    colorbar.ax.set_title("Rainfall (mm)", fontsize=9, color="#415868", loc="left")
    fig.savefig(output, dpi=150, bbox_inches="tight", pad_inches=0.16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "example.npz")
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(2)
    generator = Generator.load(args.checkpoint, args.device)
    hours, maps = read_maps(args.input)
    seeds = [args.seed, args.seed + 1]
    days = []
    columns = []
    for seed in seeds:
        forecast = generator.start(maps[0], hours[0], seed=seed)
        day = torch.stack([forecast.advance()[0, 0] for _ in range(8)]).cpu().numpy()
        days.append(day)
        columns.append((f"Seed {seed}", six_hour_rain(day)))
    # Reference maps are only read by the plot, after both forecasts are complete.
    if len(maps) >= 9:
        label = "ERA5" if args.input.resolve() == (DATA / "example.npz").resolve() else "Reference"
        columns.insert(0, (label, six_hour_rain(maps[1:9])))

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "forecast.npz",
        fields=np.stack(days),
        hour=hours[0] + STEP * np.arange(1, 9),
        seed=seeds,
        channels=KEYS,
        units=UNITS,
        latitude=LAT,
        longitude=LON,
    )
    plot_rain(columns, hours[0], args.out / "rainfall.png")
    print(
        f"Generated two 24-hour simulations on {generator.device}. Saved forecast.npz and rainfall.png to {args.out}."
    )


if __name__ == "__main__":
    main()
