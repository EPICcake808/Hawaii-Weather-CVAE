"""Corrections for local changes in rain intensity and the formation of heavy rain."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .grid import VIEW

TRANSITION_MM = 5.0


class TransitionRefiner(nn.Module):
    """Adjust rain based on recent weather and a proposed three-hour step."""

    def __init__(self):
        super().__init__()
        width = 8
        # Eight current fields, eight proposed changes, eight historical
        # tendencies, and one flag distinguishing missing history from no change.
        self.features = nn.Sequential(
            nn.Conv2d(25, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.transition = nn.Conv2d(width, 2, 1)
        self.amount = nn.Conv2d(width + 2, 2, 1)
        # Start with zero correction so fine-tuning begins at the CVAE forecast.
        nn.init.zeros_(self.amount.weight)
        nn.init.zeros_(self.amount.bias)

    def forward(self, model, now, old, present, baseline_next):
        """Return normalized next maps and raw [B,2,H,W] transition outputs."""
        available = present.reshape(-1, 1, 1, 1).to(now.dtype)
        inputs = torch.cat(
            (
                now,
                baseline_next - now,
                (now - old) * available,
                available.expand(-1, 1, *now.shape[-2:]),
            ),
            dim=1,
        ).clamp(-8, 8)
        features = self.features(inputs)
        logits = self.transition(features)
        signal = logits.sigmoid()
        amount = self.amount(torch.cat((features, signal), dim=1)).float()

        rain_norm = baseline_next[:, 4:5].float()
        rain_mm = (
            (rain_norm * model.std[4:5] + model.mean[4:5])
            .clamp(0, math.log1p(500.0))
            .expm1()
            .clamp_max(500.0)
        )
        # A weak reverse gradient keeps both branches trainable at zero.
        gain, decay = F.leaky_relu(amount.tanh(), negative_slope=0.10).chunk(2, dim=1)
        delta = 9.0 * signal[:, :1].float() * gain - 0.70 * signal[:, 1:].float() * decay * rain_mm
        delta = torch.minimum(torch.maximum(delta, -rain_mm), 500.0 - rain_mm)
        # log(1 + corrected rain) - log(1 + original rain); exact zero for
        # an untouched map. The baseline generator already bounds rain at 500.
        corrected = rain_norm + torch.log1p(delta / (1.0 + rain_mm)) / model.std[4:5]
        return torch.cat((baseline_next[:, :4], corrected, baseline_next[:, 5:]), dim=1), logits


def transition_loss(logits, observed_current_rain, observed_next_rain):
    """Supplemental loss on observed transitions across 5 mm per three hours.

    Each input is a physical rain map [B,H,W] or [B,1,H,W]. A pixel can begin
    receiving heavy rain when a band moves over it, so an onset is a local
    threshold crossing. Positive weighting gives rare events more influence.
    """

    def observed_wet(rain):
        if rain.ndim == 3:
            rain = rain.unsqueeze(1)
        if rain.shape != logits[:, :1].shape:
            raise ValueError("Rain labels must match the logit batch and spatial dimensions.")
        return rain[:, :, VIEW, VIEW] >= TRANSITION_MM

    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError("Expected two spatial transition logits per model path.")
    wet, next_wet = observed_wet(observed_current_rain), observed_wet(observed_next_rain)
    crossed = torch.cat((~wet & next_wet, wet & ~next_wet), dim=1).to(torch.float32)
    scores = logits[:, :, VIEW, VIEW].float()
    return F.binary_cross_entropy_with_logits(scores, crossed, pos_weight=scores.new_tensor(12.0))


RAIN = slice(4, 5)
MAX_INCREMENT_MM = 12.0
SPATIAL_RADIUS = 3
NOISE_PERSISTENCE = 0.55


class GrowthHead(nn.Module):
    """Predict local event odds and the extra mm to add if the event is sampled.

    `current` is the latest available weather map. `proposed` is the frozen
    generator's next three-hour map, available in full before rendering.
    Neither input includes a verifying observation from the future.
    """

    def __init__(self, width=12):
        super().__init__()
        if type(width) is not int or not 2 <= width <= 128:
            raise ValueError("Expected a hidden width between 2 and 128")
        self.width = width
        self.register_buffer(
            "center",
            torch.tensor([0.0, 0.0, 291.0, 0.5, 0.0, 0.0, 0.0, 7.0]).view(1, 8, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "scale",
            torch.tensor([8.0, 8.0, 7.0, 0.35, 1.0, 12.0, 12.0, 4.0]).view(1, 8, 1, 1),
            persistent=False,
        )
        self.local = nn.Sequential(nn.Conv2d(16, width, 3, padding=1), nn.SiLU())
        self.regional = nn.Sequential(nn.Conv2d(16, width, 3, padding=1), nn.SiLU())
        self.combine = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.SiLU())
        self.outputs = nn.Conv2d(width, 2, 1)
        with torch.no_grad():
            self.outputs.bias.copy_(torch.tensor([-4.5, -1.8]))

    def scaled(self, maps):
        maps = maps.float()
        channels = torch.cat((maps[:, :4], maps[:, RAIN].clamp_min(0).log1p(), maps[:, 5:]), dim=1)
        return ((channels - self.center) / self.scale).clamp(-8, 8)

    def forward(self, current, proposed):
        """Physical [B,8,H,W] -> event logit and conditional extra mm, both [B,1,H,W]."""
        if current.shape != proposed.shape or current.ndim != 4 or current.shape[1] != 8:
            raise ValueError("Expected matched physical [batch,8,height,width] weather maps")
        now, nxt = self.scaled(current), self.scaled(proposed)
        features = torch.cat((nxt, nxt - now), dim=1)
        local = self.local(features)
        regional = self.regional(F.avg_pool2d(features, 4, ceil_mode=True))
        regional = F.interpolate(
            regional, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        logits, intensity = (
            self.outputs(self.combine(torch.cat((local, regional), dim=1))).float().chunk(2, dim=1)
        )
        return logits, MAX_INCREMENT_MM * intensity.sigmoid()


def apply_growth(model, normalized_proposal, proposed_rain, extra):
    """Preserve the precise normalized state where extra is zero, including all other channels."""
    extra = torch.minimum(extra, (500.0 - proposed_rain).clamp_min(0))
    rain_increment = torch.log1p(extra / (1.0 + proposed_rain)) / model.std[RAIN]
    return torch.cat(
        (
            normalized_proposal[:, :4],
            normalized_proposal[:, RAIN] + rain_increment,
            normalized_proposal[:, 5:],
        ),
        dim=1,
    )


class RainNoise:
    """Correlate random draws across nearby cells and successive weather maps."""

    def __init__(self, opening, seed):
        self.shape = (
            len(opening),
            1,
            opening.size(-2) + 2 * SPATIAL_RADIUS,
            opening.size(-1) + 2 * SPATIAL_RADIUS,
        )
        # The independent stream preserves each original latent draw for matched comparisons.
        self.rng = torch.Generator(device=opening.device)
        self.rng.manual_seed((int(seed) + 0x71F0ECD) % (2**63))
        axis = torch.arange(
            -SPATIAL_RADIUS, SPATIAL_RADIUS + 1, device=opening.device, dtype=torch.float32
        )
        spatial = torch.exp(-axis.square() / (2 * 1.4**2))
        kernel = torch.outer(spatial, spatial)
        self.kernel = (kernel / kernel.square().sum().sqrt())[None, None]
        self.noise = None

    def sample_uniform(self):
        white = torch.randn(
            self.shape, device=self.kernel.device, dtype=torch.float32, generator=self.rng
        )
        # Valid convolution with iid noise beyond the boundary gives each location
        # unit marginal Gaussian variance. Correlation makes connected rainy regions.
        fresh = F.conv2d(white, self.kernel)
        if self.noise is not None:
            fresh = NOISE_PERSISTENCE * self.noise + math.sqrt(1 - NOISE_PERSISTENCE**2) * fresh
        self.noise = fresh
        return torch.special.ndtr(fresh)
