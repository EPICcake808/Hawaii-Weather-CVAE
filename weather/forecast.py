"""Generate a day of weather from one map, in three-hour steps."""

from pathlib import Path

import torch

from .grid import SIZE, STEP, WEIGHTS
from .model import OpeningRainPolicy, WeatherModel
from .rain import GrowthHead, RainNoise, TransitionRefiner, apply_growth
from .router import assess


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


class Generator:
    """One set of weights can drive several independently seeded forecasts."""

    def __init__(self, model, transition, growth, router):
        self.model = model.eval()
        self.device = model.mean.device
        self.transition = transition.eval()
        self.growth = growth.eval() if growth is not None else None
        self.router = router

    @classmethod
    def load(cls, checkpoint=WEIGHTS, device="auto"):
        device = device_for(device)
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if record["format"] != "hawaii-weather-v1":
            raise ValueError("Expected a Hawaiʻi CVAE checkpoint.")
        model = WeatherModel(record["stats"], **record["model_config"])
        model.load_state_dict(record["weights"])
        model.storm_policy = OpeningRainPolicy(model.output, record["opening_rain_policy"])
        transition = TransitionRefiner()
        transition.load_state_dict(record["transition"])
        growth = GrowthHead()
        growth.load_state_dict(record["growth"])
        return cls(model.to(device), transition.to(device), growth.to(device), record["router"])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model = self.model
        policy = model.storm_policy
        weights = {
            k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("storm_policy.")
        }
        record = {
            "format": "hawaii-weather-v1",
            "stats": model.stats,
            "model_config": model.config,
            "weights": weights,
            "opening_rain_policy": {
                "rain_mm": policy.rain_mm,
                "min_cells": policy.min_cells,
                "wet_weight": policy.weight[11:13].detach().cpu().clone(),
                "wet_bias": policy.bias[11:13].detach().cpu().clone(),
            },
            "transition": self.transition.state_dict(),
            "growth": self.growth.state_dict(),
            "router": self.router,
        }
        temporary = path.with_suffix(".pt.tmp")
        torch.save(record, temporary)
        temporary.replace(path)

    @torch.inference_mode()
    def start(self, opening, utc_hour, *, seed=100, members=1, variant="full"):
        """Accept one [8,80,80] map or a batch, with UTC hours since 1970-01-01."""
        fields = torch.as_tensor(opening, dtype=torch.float32, device=self.device)
        if fields.ndim == 3:
            fields = fields.unsqueeze(0)
        if fields.ndim != 4 or fields.shape[1:] != (8, SIZE, SIZE) or not len(fields):
            raise ValueError("Expected a map or batch of maps with eight 80 × 80 fields.")
        if (
            not fields.isfinite().all()
            or (fields[:, 2] <= 0).any()
            or (fields[:, 3] < 0).any()
            or (fields[:, 3] > 1).any()
            or (fields[:, [4, 7]] < 0).any()
        ):
            raise ValueError("Check the temperature, cloud fraction, rain and humidity units.")
        hours = torch.as_tensor(utc_hour, device=self.device).reshape(-1)
        if (
            len(hours) != len(fields)
            or not hours.isfinite().all()
            or not (hours == hours.long()).all()
        ):
            raise ValueError("Supply an integer UTC hour for each starting map.")
        if (
            not isinstance(members, int)
            or members < 1
            or not isinstance(seed, int)
            or not 0 <= seed < 2**63
        ):
            raise ValueError("Use a positive member count and a nonnegative 63-bit seed.")
        if variant not in ("base", "routed", "full"):
            raise ValueError("Choose base, routed or full.")
        return Forecast(self, fields, hours.long(), seed, members, variant)


class Forecast:
    """Keep the previous map, the current map and the random state for one run."""

    def __init__(self, generator, opening, hours, seed, members, variant):
        self.model = generator.model
        self.batch = len(opening)
        self.members = members
        self.steps = 0
        self.hour = hours.repeat(members)
        self.now = self.model.normalize(opening).repeat(members, 1, 1, 1)
        self.previous = torch.zeros_like(self.now)
        self.has_previous = self.now.new_zeros(len(self.now))
        self.random = torch.Generator(device=opening.device).manual_seed(seed)
        self.current = opening.repeat(members, 1, 1, 1)
        self.head = self.model.output
        self.transition = None
        self.growth = None
        if variant == "base":
            return

        # The classifier sees only the initial map. Each member keeps that decision.
        self.head = self.model.storm_policy.choose(opening, members, self.model.output)
        _, calm, routed = assess(opening, generator.router)
        if routed.any():
            self.transition = generator.transition
            self.routed = self.mask(routed)
        if variant == "full" and calm.any():
            self.growth = generator.growth
            self.calm = self.mask(calm)
            self.noise = RainNoise(self.current, seed)

    def mask(self, flags):
        return torch.as_tensor(flags, device=self.now.device).repeat(self.members).view(-1, 1, 1, 1)

    @torch.inference_mode()
    def advance(self):
        """Return [members, batch, fields, latitude, longitude] in physical units."""
        if self.steps == 8:
            raise StopIteration("This forecast has reached 24 hours.")
        proposal = self.model.sample(
            self.now, self.previous, self.has_previous, self.hour, self.random, self.head
        )
        if self.transition is not None:
            refined, _ = self.transition(
                self.model, self.now, self.previous, self.has_previous, proposal
            )
            proposal = torch.where(self.routed, refined, proposal)

        fields = self.model.physical(proposal)
        if self.growth is not None:
            logits, amount = self.growth(self.current, fields)
            extra = self.calm * amount * (self.noise.sample_uniform() < logits.sigmoid())
            rain = fields[:, 4:5]
            # Change both the displayed rain and the input to the next step.
            proposal = apply_growth(self.model, proposal, rain, extra)
            fields[:, 4:5] = torch.where(extra > 0, (rain + extra).clamp_max(500), rain)

        self.previous, self.now = self.now, proposal
        self.current = fields
        self.hour = self.hour + STEP
        self.steps += 1
        self.has_previous.fill_(1)
        return fields.view(self.members, self.batch, 8, SIZE, SIZE)
