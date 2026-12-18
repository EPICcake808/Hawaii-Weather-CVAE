"""Fit the rain components after training the regional CVAE."""

import math
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .forecast import Generator
from .grid import VIEW, physical
from .losses import storm_loss, two_member_crps
from .model import OpeningRainPolicy
from .rain import GrowthHead, TransitionRefiner, transition_loss
from .router import assess, fit_router


def update_rain(model, optimizer, training, ids, random, device, use_amp):
    packed, clock = training.batch(ids, 0, 8, device)
    frames = model.unpack(packed)
    now = model.normalize(frames[:, 0]).repeat(2, 1, 1, 1)
    old = torch.zeros_like(now)
    has_old = torch.zeros(len(now), device=device)
    clock = clock.repeat(2)
    optimizer.zero_grad(set_to_none=True)
    segment = 0.0
    for t in range(8):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            nxt = model.sample(now, old, has_old, clock + 3 * t, random)
        rain = model.physical(nxt)[:, 4, VIEW, VIEW].reshape(2, len(ids), 64, 64)
        if t % 2 == 0:
            first = rain
        else:
            truth = frames[:, t : t + 2, 4, VIEW, VIEW].sum(1)
            loss = storm_loss(first + rain, truth)
            segment = segment + loss / 4
        old, now = now, nxt
        has_old = torch.ones_like(has_old)
        # Four successive transitions share a graph. A +12 h error reaches the opening step.
        if (t + 1) % 4 == 0:
            if not torch.isfinite(segment):
                raise FloatingPointError("Nonfinite storm loss")
            segment.backward()
            segment = 0.0
            old, now = old.detach(), now.detach()
    torch.nn.utils.clip_grad_norm_(model.output.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def tune_rain_rows(model):
    model.requires_grad_(False)
    model.output.requires_grad_(True)
    # Rows 11 and 12 predict growth/decay of carried rain and local rain formation.
    # Zero weight decay keeps all masked rows bit-identical to their starting values.
    for tensor in model.output.parameters():
        mask = torch.zeros_like(tensor)
        mask[11:13] = 1
        tensor.register_hook(lambda grad, mask=mask: grad * mask)


def wet_opening_cutoff(training):
    """Upper quartile of opening heavy-shower coverage in the training maps alone."""
    if training.split != "train":
        raise ValueError("Fit the opening threshold on training maps")
    counts = []
    for start in range(0, len(training.maps), 64):
        rain = training.maps[start : start + 64, 4, VIEW, VIEW]
        counts.extend(np.count_nonzero(rain >= 500, axis=(-1, -2)))  # 5 mm at 0.01 mm/unit
    return max(1, math.ceil(float(np.quantile(counts, 0.75))))


def train_wet_head(model, training, device, amp, smoke):
    """Fine-tune two output channels on full days, keeping all other weights frozen."""
    tuned = deepcopy(model)
    tune_rain_rows(tuned)
    optimizer = torch.optim.Adam(tuned.output.parameters(), lr=0.0012)
    rng = np.random.default_rng(51)
    random = torch.Generator(device=device).manual_seed(51)
    for _ in range(1 if smoke else 4 * 24):
        ids = training.sample_training(rng, 2, 0.4)
        update_rain(tuned, optimizer, training, ids, random, device, amp)

    # Continue twice from the same wet head. Average the two sets of rain weights.
    weights, biases = [], []
    for seed in (73, 119):
        branch = deepcopy(tuned)
        tune_rain_rows(branch)
        for step in range(1 if smoke else 96):
            if step in (0, 32):
                optimizer = torch.optim.Adam(branch.output.parameters(), lr=3e-4)
            rng = np.random.default_rng([seed, step])
            ids = training.sample_training(rng, 2, 0.4)
            random = torch.Generator(device=device).manual_seed(seed * 100003 + step)
            update_rain(branch, optimizer, training, ids, random, device, amp)
        weights.append(branch.output.weight[11:13].detach().clone())
        biases.append(branch.output.bias[11:13].detach().clone())

    policy = {
        "rain_mm": 5.0,
        "min_cells": wet_opening_cutoff(training),
        "wet_weight": torch.stack(weights).mean(0),
        "wet_bias": torch.stack(biases).mean(0),
    }
    model.storm_policy = OpeningRainPolicy(model.output, policy)


def update_transition(model, refiner, optimizer, training, ids, random, device, amp):
    """Unroll both prior draws for a full day; propagate gradients through two 6h windows at a time."""
    packed, clock = training.batch(ids, 0, 8, device)
    frames = model.unpack(packed)
    opening = frames[:, 0]
    head = model.storm_policy.choose(opening, 2, model.output)
    now = model.normalize(opening).repeat(2, 1, 1, 1)
    old = torch.zeros_like(now)
    present = now.new_zeros(len(now))
    clock = clock.repeat(2)
    truth = frames[:, :, 4]
    target = model.normalize(frames)
    optimizer.zero_grad(set_to_none=True)
    segment = 0.0
    for t in range(8):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            baseline_next = model.sample(now, old, present, clock + 3 * t, random, head)
            nxt, logits = refiner(model, now, old, present, baseline_next)
        ensemble = nxt.float().reshape(2, len(ids), 8, *nxt.shape[-2:])
        point = two_member_crps(ensemble[..., VIEW, VIEW], target[:, t + 1, :, VIEW, VIEW])
        pred_rain = model.physical(ensemble)[:, :, 4, VIEW, VIEW]
        step_loss = 0.40 * point / 8
        # The labels describe cells that crossed the threshold in either direction.
        aux = transition_loss(
            logits.float(), truth[:, t].repeat(2, 1, 1), truth[:, t + 1].repeat(2, 1, 1)
        )
        step_loss = step_loss + 0.12 * aux / 8
        if t % 2 == 0:
            first = pred_rain
        else:
            observed = truth[:, t : t + 2, VIEW, VIEW].sum(1)
            rain = storm_loss(first + pred_rain, observed)
            step_loss = step_loss + rain / 4
        segment = segment + step_loss
        old, now = now, nxt
        present = torch.ones_like(present)
        if (t + 1) % 4 == 0:
            if not torch.isfinite(segment.detach()):
                raise FloatingPointError("Nonfinite transition loss")
            segment.backward()
            segment = 0.0
            old, now = old.detach(), now.detach()
    torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def train_transition(model, training, device, amp, smoke):
    torch.manual_seed(73)
    refiner = TransitionRefiner().to(device)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=0.001)
    for step in range(1 if smoke else 192):
        rng = np.random.default_rng([73, step])
        ids = training.sample_training(rng, 2, active_fraction=0)
        random = torch.Generator(device=device).manual_seed(73 * 100003 + step)
        update_transition(model, refiner, optimizer, training, ids, random, device, amp)
    return refiner.eval()


def growth_examples(generator, training, smoke):
    """Use the generator's own errors as examples for the last rainfall correction."""
    candidates = training.starts
    candidates = candidates[candidates + 9 < len(training.hour)]
    continuous = training.hour[candidates + 9] == training.hour[candidates] + 27
    initial = training.maps[candidates, 4, VIEW, VIEW]
    calm = (initial >= 500).sum((-2, -1)) <= 2
    eligible = candidates[continuous & calm]
    count = 2 if smoke else 384
    ids = np.random.default_rng(14531).choice(eligible, size=count, replace=False)

    # The network learns from successive generated maps. Observations supply labels.
    states = torch.empty((count, 9, 8, 80, 80))
    for start in range(0, count, 4):
        selected = ids[start : start + 4]
        opening = physical(training.maps[selected])
        states[start : start + len(selected), 0] = torch.from_numpy(opening)
        routed = assess(opening, generator.router)[2]
        for use_refiner in (False, True):
            keep = np.flatnonzero(routed == use_refiner)
            if not len(keep):
                continue
            seed = 14531 + start + 1000 * int(use_refiner)
            world = generator.start(
                opening[keep], training.hour[selected[keep]], variant="routed", seed=seed
            )
            for step in range(1, 9):
                states[start + keep, step] = world.advance()[0].cpu()
    rain = training.maps[ids[:, None] + np.arange(1, 10), 4, VIEW, VIEW]
    return states, torch.from_numpy(rain.astype(np.int32))


def train_growth(generator, training, device, smoke):
    states, rain = growth_examples(generator, training, smoke)
    torch.manual_seed(4169)
    head = GrowthHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    steps = 2 if smoke else 600
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)
    rng = np.random.default_rng(4169)
    for _ in range(steps):
        cases = rng.integers(0, len(states), size=8)
        times = rng.integers(0, 8, size=8)
        now = states[cases, times].to(device)
        proposal = states[cases, times + 1].to(device)
        first = rain[cases, times].to(device)
        second = rain[cases, times + 1].to(device)
        event = (first + second >= 1000).float()
        extra = (0.01 * first - proposal[:, 4, VIEW, VIEW]).clamp(0, 12)
        logits, amount = head(now, proposal)
        event_loss = F.binary_cross_entropy_with_logits(logits[:, 0, VIEW, VIEW], event)
        error = F.smooth_l1_loss(amount[:, 0, VIEW, VIEW].log1p(), extra.log1p(), reduction="none")
        amount_loss = (event * error).sum() / event.sum().clamp_min(1)
        loss = event_loss + 0.02 * amount_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
    return head.eval()


def fine_tune(model, training, smoke):
    model.eval().requires_grad_(False)
    device = model.mean.device
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print("Fitting the rain outputs and opening classifier.", flush=True)
    train_wet_head(model, training, device, amp, smoke)
    router = fit_router(training)
    print("Fitting the transition model.", flush=True)
    transition = train_transition(model, training, device, amp, smoke)
    generator = Generator(model, transition, None, router)
    print("Fitting the growth model.", flush=True)
    generator.growth = train_growth(generator, training, device, smoke)
    return generator
