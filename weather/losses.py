"""Paired prior paths, supervised rain growth and decay, and a conditional VAE loss."""

import math

import torch
from torch.nn import functional as F

from .grid import VIEW


def event_loss(prediction, reference, last_observed):
    # A threshold applies to the sum of two adjacent THREE-hour amounts.
    probability = torch.sigmoid((prediction.clamp_min(0).log1p() - math.log(11)) / 0.25).mean(0)
    event = (reference >= 10).float()
    was_heavy = last_observed >= 10
    weights = 1 + event * (9 + 4 * (~was_heavy).float()) + (1 - event) * was_heavy.float() * 3
    brier = (weights * (probability - event).square()).sum() / weights.sum()
    forecast_frac = F.avg_pool2d(probability[:, None], 5, 1, 2, count_include_pad=False)
    true_frac = F.avg_pool2d(event[:, None], 5, 1, 2, count_include_pad=False)
    # A floor keeps short quiet minibatches from dominating this normalized score.
    fractions = (forecast_frac - true_frac).square().mean() / (
        0.02 + forecast_frac.square().mean() + true_frac.square().mean()
    )
    return brier + 0.45 * fractions


def backward_batch(model, packed, hours, steps, beta, generator, amp_dtype, fraction):
    # History, starting map and targets. The rollout feeds its own predictions back.
    device = hours.device
    physical = model.unpack(packed)
    maps = model.normalize(physical)
    batch = len(maps)
    prior_old, prior_now = maps[:, 1].repeat(2, 1, 1, 1), maps[:, 2].repeat(2, 1, 1, 1)
    present = (torch.rand(batch, device=device, generator=generator) < 0.5).float().repeat(2)
    clock = hours.repeat(2)
    pair_start = physical[:, 2, 4, VIEW, VIEW].unsqueeze(0).expand(2, -1, -1, -1)
    initial_six = physical[:, 1, 4, VIEW, VIEW] + physical[:, 2, 4, VIEW, VIEW]
    actual_previous_six = initial_six
    segment = prior_now.new_zeros(())
    totals = prior_now.new_zeros(4)
    weights = prior_now.new_tensor([0.9, 0.9, 0.75, 1.0, 1.75, 0.5, 0.5, 0.6]).view(1, 8, 1, 1)
    for t in range(steps):
        target = maps[:, 3 + t]
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            ctx = model.context(prior_now, prior_old, present, clock + 3 * t)
            p = model.distribution(ctx, prior_now)
            following = model.decode(prior_now, ctx, model.draw(p, generator))
            if t == 0:
                # The posterior sees the target only in the auxiliary reconstruction branch.
                single = tuple(c[:batch] for c in ctx)
                q = model.distribution(single, prior_now[:batch], target)
                recon = model.decode(prior_now[:batch], single, model.draw(q, generator))
        point = following.float().reshape(2, batch, 8, 80, 80)
        crps = (point - target).abs().mean(0) - 0.25 * (point[0] - point[1]).abs()
        whole = (crps * weights).mean() / weights.mean()
        central = (crps[..., VIEW, VIEW] * weights).mean() / weights.mean()
        score = 0.35 * whole + 0.65 * central
        rain = model.physical(point)[:, :, 4, VIEW, VIEW]
        truth3 = physical[:, 3 + t, 4, VIEW, VIEW]
        truth_six = truth3 + physical[:, 2 + t, 4, VIEW, VIEW]
        events = event_loss(rain + pair_start, truth_six, actual_previous_six)
        segment = segment + (score + 0.17 * events) / steps
        totals[0] += score.detach() / steps
        totals[1] += events.detach() / steps
        if t == 0:
            pm, pv = p[0][:batch], p[1][:batch]
            qm, qv = q
            kl = 0.5 * (pv - qv + ((qv - pv).exp()) + (qm - pm).square() * (-pv).exp() - 1)
            divergence = kl.mean((0, 2, 3)).clamp_min(0.02).mean()
            reconstruction = F.smooth_l1_loss(recon.float(), target) + 0.25 * F.smooth_l1_loss(
                recon[:, 4], target[:, 4]
            )
            segment = segment + 0.35 * reconstruction + beta * divergence
            totals[2:] = torch.stack((reconstruction.detach(), kl.mean().detach()))
        prior_old, prior_now = prior_now, following
        pair_start = rain
        actual_previous_six = truth_six
        present = torch.ones_like(present)
        if (t + 1) % 2 == 0 or t + 1 == steps:
            if not torch.isfinite(segment.detach()):
                raise FloatingPointError("Nonfinite CVAE training loss.")
            (segment * fraction).backward()
            segment = following.new_zeros(())
            prior_old, prior_now, pair_start = (
                prior_old.detach(),
                prior_now.detach(),
                pair_start.detach(),
            )
    return totals.detach()


def two_member_crps(samples, target):
    """Empirical CRPS for two equally weighted draws, averaged over remaining axes."""
    return (samples - target).abs().mean() - 0.25 * (samples[0] - samples[1]).abs().mean()


def storm_loss(rain, truth):
    """rain is [two members, starts, y, x]; both amounts are physical six-hour mm."""
    pred = rain.clamp_min(0).log1p()
    obs = truth.clamp_min(0).log1p()
    pixel = two_member_crps(pred, obs)

    # Compare the wettest parts of EACH map before any spatial or ensemble averaging.
    # A displaced core still receives a training signal for its intensity.
    ranks = (8, 32, 128)
    top_p = pred.flatten(-2).topk(ranks[-1]).values
    top_o = obs.flatten(-2).topk(ranks[-1]).values
    tail = torch.stack(
        [two_member_crps(top_p[..., :k].mean(-1), top_o[..., :k].mean(-1)) for k in ranks]
    ).mean()

    # Compare local coverage as well, so putting strong rain anywhere is insufficient.
    # Apply the same smooth threshold to the two fields, including genuinely dry maps.
    threshold = math.log1p(10)

    def smooth(x):
        return torch.sigmoid((x - threshold) / 0.24)

    p = F.avg_pool2d(smooth(pred.flatten(0, 1))[:, None], 7, 3, 3, count_include_pad=False)
    p = p.reshape(*rain.shape[:2], *p.shape[-2:])
    o = F.avg_pool2d(smooth(obs)[:, None], 7, 3, 3, count_include_pad=False)[:, 0]
    location = (
        (p - o).square().mean((-1, -2)) / (0.002 + (p.square() + o.square()).mean((-1, -2)))
    ).mean()
    return pixel + 0.30 * tail + 0.12 * location
