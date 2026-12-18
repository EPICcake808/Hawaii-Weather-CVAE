"""Train the CVAE, select a checkpoint and fit the rainfall components."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from weather.data import Episodes
from weather.forecast import device_for
from weather.grid import DATA, VIEW
from weather.losses import backward_batch
from weather.model import WeatherModel
from weather.tuning import fine_tune


def horizon(epoch, epochs):
    if epoch < math.ceil(epochs * 0.1):
        return 2
    if epoch < math.ceil(epochs * 0.3):
        return 4
    return 8


def update_model(model, training, optimizer, update, total, steps, batch, dtype):
    device = model.mean.device
    # Warm up the learning rate and the KL term on separate schedules.
    warmup = max(1, min(250, total // 15))
    progress = max(0, update - warmup) / max(1, total - warmup)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    lr = 2.5e-4 * min(1, (update + 1) / warmup) * (0.1 + 0.9 * cosine)
    optimizer.param_groups[0]["lr"] = lr
    beta = 0.025 * min(1, (update + 1) / max(1, total * 0.15))
    rng = np.random.default_rng(27 + update * 1723)
    ids = training.sample_training(rng, batch, active_fraction=0.2)
    random = torch.Generator(device=device).manual_seed(27 + update * 7829)
    optimizer.zero_grad(set_to_none=True)
    terms = torch.zeros(4, device=device)
    # Accumulate gradients over at most three windows at a time.
    for start in range(0, batch, 3):
        window = ids[start : start + 3]
        packed, hours = training.batch(window, -2, steps, device)
        weight = len(window) / batch
        terms += weight * backward_batch(model, packed, hours, steps, beta, random, dtype, weight)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    optimizer.step()
    return terms.cpu().numpy()


def six_hour_fields(maps):
    """Pair consecutive rain amounts and keep the other fields at the end of each interval."""
    fields = maps[..., 1::2, :5, VIEW, VIEW].clone()
    fields[..., 4, :, :] += maps[..., ::2, 4, VIEW, VIEW]
    fields[..., 4, :, :] = fields[..., 4, :, :].clamp_min(0).log1p()
    return fields


@torch.inference_mode()
def validation_score(model, validation):
    """Average ensemble CRPS over the four lead times, with extra weight on rain."""
    model.eval()
    device = model.mean.device
    # Fixed scales from the original six-hour training set for u10, v10, t2m, clouds and log rain.
    scale = model.mean.new_tensor(
        [3.1185876427, 2.9242551145, 1.6377008467, 0.31729556, 0.41514615]
    )[:, None, None]
    members = 4
    ranks = (2 * torch.arange(members, device=device) - members + 1).view(members, 1, 1, 1, 1, 1)
    ids = validation.selection_cases()
    scores = []
    for j in range(0, len(ids), 2):
        windows = ids[j : j + 2]
        packed, hours = validation.batch(windows, 0, 8, device)
        maps = model.unpack(packed)
        target = six_hour_fields(maps[:, 1:]) / scale
        now = model.normalize(maps[:, 0]).repeat(members, 1, 1, 1)
        old = torch.zeros_like(now)
        present = now.new_zeros(len(now))
        random = torch.Generator(device=device).manual_seed(8191 + j)
        samples = []
        for step in range(8):
            old, now = (
                now,
                model.sample(now, old, present, hours.repeat(members) + step * 3, random),
            )
            present.fill_(1)
            samples.append(model.physical(now))
        predictions = (
            six_hour_fields(torch.stack(samples, 1)).reshape(members, len(windows), 4, 5, 64, 64)
            / scale
        )
        deviation = (predictions - target).abs().mean(0)
        spread = (predictions.sort(0).values * ranks).sum(0) / members**2
        crps = deviation - spread
        scores.extend(
            (0.75 * crps.mean((1, 2, 3, 4)) + 0.25 * crps[:, :, 4].mean((1, 2, 3))).tolist()
        )
    return float(np.mean(scores))


def train(args):
    device = device_for(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(27)
    if device.type == "cuda":
        torch.cuda.set_device(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    training = Episodes(args.data, "train", smoke=args.smoke)
    validation = Episodes(args.data, "val", smoke=args.smoke)
    model = WeatherModel(training.stats()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    print(f"Training on {device} with {len(training.starts)} starting maps.", flush=True)
    best_path = args.out / "best_cvae.pt"
    best = math.inf
    misses = 0
    with (args.out / "history.csv").open("w", newline="", encoding="utf8") as history:
        writer = csv.writer(history)
        writer.writerow(
            ["epoch", "horizon_hours", "crps", "rain_event", "reconstruction", "kl", "validation"]
        )
        for epoch in range(args.epochs):
            model.train()
            steps = 8 if args.smoke else horizon(epoch, args.epochs)
            losses = []
            for j in range(args.updates):
                update = epoch * args.updates + j
                losses.append(
                    update_model(
                        model,
                        training,
                        optimizer,
                        update,
                        args.epochs * args.updates,
                        steps,
                        args.batch,
                        dtype,
                    )
                )
            score = validation_score(model, validation)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            writer.writerow([epoch + 1, 3 * steps, *np.mean(losses, axis=0), score])
            history.flush()
            print(
                f"Epoch {epoch + 1}/{args.epochs}, {steps * 3} h rollout, validation {score:.4f}",
                flush=True,
            )
            if score < best - 1e-5:
                best = score
                misses = 0
                temporary = best_path.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(best_path)
            else:
                misses += 1
                if misses == 12:
                    break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    generator = fine_tune(model, training, args.smoke)
    output = args.out / "hawaii.pt"
    generator.save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", type=Path, default=DATA / "regional")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--updates", type=int, default=120, help="Optimizer steps per epoch")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--smoke", action="store_true", help="Use the bundled three-day training sample"
    )
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.updates, args.batch = 1, 2, 2
    if min(args.epochs, args.updates, args.batch) < 1:
        parser.error("Epochs, updates and batch size must be positive.")
    args.out = args.out or Path("runs/smoke" if args.smoke else "runs/train")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.out.resolve() == (DATA.parent / "weights").resolve():
        parser.error("Choose a different output folder to protect the included weights.")
    with FileLock(args.out / ".train.lock", timeout=0):
        train(args)
