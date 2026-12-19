# Generating weather for Hawaiʻi

Say you save your game with a storm just off the coast of the Big Island. If you load that save twice, could the storm move inland in one playthrough and miss you in the other?

That was the idea behind my final project for ICS 691C at UH Mānoa. I trained a conditional variational autoencoder (CVAE) to take one weather map of Hawaiʻi and generate the next one three hours later. Feeding each new map back in gives me a full day in eight steps.

[Final report (PDF)](Hawaii_Weather_Report.pdf) · [Final test results](#final-test-on-2025-data) · [Trained model](weights/hawaii.pt)

## Running it

I used Python 3.12 and PyTorch 2.7.1. The model, a sample day and the data for both evaluations are included. Run these commands from the repository root. The demo runs on CPU or CUDA.

```bash
python -m pip install -r requirements.txt
python generate.py
```

Open `runs/demo/rainfall.png`. Each row covers six hours. The left column shows the ERA5 reanalysis. The other two start from the same map with different random seeds.

<img src="results/rainfall.png" width="620" alt="Six-hour rainfall around Hawaiʻi on May 12, 2024. ERA5 on the left and two model runs on the right.">

Look just east of the Big Island. Both runs pick up the band of rain, but by the end of the day they spread it over a much larger area than ERA5 does.

Try `python generate.py --seed 42` for a different pair. The raw maps are in `runs/demo/forecast.npz`, ordered by simulation, time, field, latitude and longitude.

## How it works

I used a CVAE so I could sample different outcomes from the same starting conditions. During training, the encoder uses the next map to help reconstruct it. The model also learns a distribution it can sample from using just the weather available so far. The KL term encourages the two distributions to agree.

Rain gave me the most trouble. Early versions would take an existing storm and fade it out over the next few steps. I used the wind fields to move the rain, then let the network learn how much should disappear or form. For wet starts, I fine-tuned the two outputs that control rain growth and decay. On calmer maps, a classifier decides when to adjust the rainfall. A separate model learned to add rain where the generator tended to miss it.

The [CVAE](weather/model.py), [loss functions](weather/losses.py) and [forecast loop](weather/forecast.py) are the best places to start reading the code.

## Final test on 2025 data

To reproduce Table 6 in the [report](Hawaii_Weather_Report.pdf), run

```bash
python test_2025/run.py
```

The script uses the CPU and writes a new copy of the scores to `test_2025/rerun/`. The four weeks in February, May, August and November 2025 were set aside until the model was frozen. They gave me 88 starting maps, six hours apart. Consecutive forecasts overlap.

| Model | First-run MAE | First-run hits | Hits in any of 8 runs | False heavy-rain cells per quiet map |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.417 mm | 1/11 | — | 0.59 |
| Base CVAE | 0.309 mm | 0/11 | 3/11 | 3.18 |
| CVAE with rain corrections | 0.368 mm | 4/11 | 6/11 | 8.16 |

Mean absolute error (MAE) covers rainfall in the last six hours of each day. Persistence assumes the starting rainfall rate stays constant, so it gives the same answer every time.

A cell counts as heavy if it receives at least 10 mm in six hours. In 11 cases, the region went from two or fewer heavy cells to at least eight in ERA5. A hit means at least one generated heavy cell was in the right place. The last column averages false alarms over 37 quiet starts with two or fewer heavy cells initially and none at the end.

The base CVAE had the lowest average error but missed all 11 developing cases on the first run. The corrections caught four of them and also produced more false alarms. For a game, I care about the first run because that's the one the player sees.

[Test setup](test_2025/README.md) · [Final scores](test_2025/summary.csv) · [Results by start](test_2025/cases.csv)

## Validation on 2019 data

```bash
python evaluate.py --device cpu
```

I used eight weeks in 2019 to compare model versions during development. This command scores 176 starts, including 21 developing cases, and saves the results in `runs/evaluation/`.

| Model | First-run MAE | First-run hits | Hits in any of 8 runs | False heavy-rain cells per quiet start |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 1.031 mm | 6/21 | 6/21 | 0.25 |
| Base CVAE | 0.691 mm | 1/21 | 2/21 | 0.06 |
| CVAE with rain corrections | 0.859 mm | 4/21 | 9/21 | 2.67 |

[CPU scores](results/summary.csv) · [Scores by starting map](results/cases.csv) · [Earlier GPU experiments](results/gpu_experiments.csv)

CPU and GPU runs use different random draws. The GPU table calls this model `pointwise`. The other rows are experiments with storm location, additional data, pretraining and scoring multiple forecasts together.

## Training

I included three days from January 2022 so you can try the training code locally.

```bash
python train.py --smoke
python generate.py --checkpoint runs/smoke/hawaii.pt --out runs/smoke/demo
```

For the full run I used 2022 and 2023 for training and eight weeks in 2024 to select the CVAE checkpoint. Epoch 34 had the lowest validation score. The [training log](test_2025/evidence/base_epochs.csv) and [model comparisons](test_2025/evidence/) are included. The download script needs Python 3.12 and access to the public ERA5 archive.

```bash
python -m pip install icechunk==2.3.1 zarr==3.4.2
python prepare_data.py
python train.py --device cuda
python evaluate.py --checkpoint runs/train/hawaii.pt --device cuda
```

If you already have the unpacked `regional_data` folder, pass its path to `train.py --data` to skip the download.

## Data

I used wind at 10 m and 700 hPa, temperature at 2 m, cloud cover, three-hour rainfall and specific humidity at 850 hPa. Each wind field has two components. I score the middle 64 × 64 cells of the 80 × 80 grid so the model can see weather moving in from outside the scored area. [Channel order and units](weather/grid.py)

Contains modified Copernicus Climate Change Service information (ERA5), accessed through Earthmover's public Icechunk archive. I cropped the fields, combined hourly rainfall into three-hour totals and stored the maps as scaled integers.

[ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47) · [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6) · [Natural Earth coastlines](https://www.naturalearthdata.com/)
