# Final evaluation on the 2025 ERA5 weeks

Run this from the project root after installing the [requirements](../requirements.txt) to reproduce Table 6 of the [final report](../Hawaii_Weather_Report.pdf).

```bash
python test_2025/run.py
```

The script uses the CPU and the weights from [commit 95bb95c](https://github.com/EPICcake808/Hawaii-Weather-CVAE/commit/95bb95cdc91282fe874c9148e2ec9d1312bcef54). It writes a fresh copy of the scores to `test_2025/rerun/`. The original scores are in [summary.csv](summary.csv) and [cases.csv](cases.csv).

I set aside the weeks of February 8–14, May 8–14, August 8–14 and November 8–14, 2025. Each week contributes 22 starting maps, six hours apart. Forecasts overlap. The dataset contains 88 starting times and 264 case rows across three methods.

## What the script measures

Each model gets one map and the time. The two CVAE variants generate eight possible days per start. Each pair of starts uses the same random seed for both variants, beginning at 43189 and increasing by two. Persistence repeats the last three-hour total twice. The reference is the sum of the two ERA5 rainfall increments ending 21 and 24 hours after the opening.

The script reuses the forecast and scoring functions from [evaluate.py](../evaluate.py). Heavy rain means at least 10 mm in six hours in a cell of the central 64 × 64 grid.

- `first_mae_mm` measures mean absolute error in the first draw across all starts.
- `first_hits` and `any_hits` count starts with at least one overlapping heavy cell on the first draw or on any draw. Only starts with at most two initial heavy cells and at least eight in the verifying map enter these counts.
- `quiet_false_cells` averages the number of predicted heavy cells over draws and starts with at most two initial heavy cells and zero verifying heavy cells.
- `ongoing_size_mae` compares the average predicted heavy-cell count to the observed count, for starts with at least eight heavy cells both initially and at verification.
- `brier` averages squared error between the fraction of draws with heavy rain at a cell and the ERA5 event indicator.

## Development records

The [evidence](evidence/) folder contains the base training settings and epoch log, two sets of intermediate 2024 comparisons, and records of the last GPU experiment. The 2024 rainfall MAE in those intermediate comparisons scores the ensemble mean. The 2019 CPU comparison in the project root and the 2025 test score the first sample for MAE. The score definitions matter when comparing versions.

The final GPU study trained six variants with two seeds each. The shifted map reused the existing risk model. The 88 development starts were part of the 528 historical starts. The other 440 starts were used for screening. The 176 starts labeled “fresh” in the GPU records refer to 2019. The model selection record predates the 2025 evaluation.

## Data

Contains modified Copernicus Climate Change Service information from [ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47) and [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6), through Earthmover snapshot `VKGPX45BPEQJMVZZXZEG`. The week files came from the original regional data archive. [Checksums](data/checksums.json) match the four test entries in the original manifest. See [weather/grid.py](../weather/grid.py) for channel order and units.
