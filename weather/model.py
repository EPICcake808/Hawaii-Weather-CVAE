"""Conditional weather generator on an 80 × 80 grid. Each step is three hours."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .grid import LAT, LON, OFFSETS, SCALES, SIZE, VIEW


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(4, cout),
        nn.SiLU(),
    )


def up(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


class OpeningRainPolicy(nn.Module):
    """Choose a frozen rain head per simulated world from its initial three-hour rain map."""

    def __init__(self, base_head, settings):
        super().__init__()
        self.min_cells = int(settings["min_cells"])
        self.rain_mm = float(settings["rain_mm"])
        if (
            not 1 <= self.min_cells <= 64 * 64
            or not math.isfinite(self.rain_mm)
            or self.rain_mm <= 0
        ):
            raise ValueError("Invalid starting rainfall threshold")
        w, b = settings["wet_weight"], settings["wet_bias"]
        if w.shape != base_head.weight[11:13].shape or b.shape != (2,):
            raise ValueError("Incompatible wet-weather rain head")
        if not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite wet-weather weights")
        # Pre-assemble the wet head once. A single world runs the same 13-output convolution.
        self.register_buffer("weight", torch.cat((base_head.weight[:11].detach(), w), dim=0))
        self.register_buffer("bias", torch.cat((base_head.bias[:11].detach(), b), dim=0))

    def forward(self, features):
        return F.conv2d(features, self.weight, self.bias)

    def choose(self, opening, members, base_head):
        wet = (opening[:, 4, VIEW, VIEW] >= self.rain_mm).sum((-1, -2)) >= self.min_cells
        if wet.all().item():
            return self
        if not wet.any().item():
            return base_head
        # Mixed batches share the entire backbone. Only the final two wet channels are extra.
        mask = wet.repeat(members).view(-1, 1, 1, 1)

        def mixed(features):
            original = base_head(features)
            wet_rain = F.conv2d(features, self.weight[11:13], self.bias[11:13])
            return torch.cat((original[:, :11], torch.where(mask, wet_rain, original[:, 11:13])), 1)

        return mixed


class WeatherModel(nn.Module):
    """Conditional VAE with a spatial latent and skip connections.

    The prior reads the opening weather. The posterior also gets the observed
    change during training. Generation only calls the prior.
    """

    def __init__(self, stats, width=24, latent=4):
        super().__init__()
        self.config = {"width": width, "latent": latent}
        self.stats = stats
        if width < 8 or width % 4 or latent < 1:
            raise ValueError("Invalid width or latent dimension")
        for name, values in [
            ("mean", stats["mean"]),
            ("std", stats["std"]),
            ("scale", SCALES),
            ("offset", OFFSETS),
        ]:
            self.register_buffer(
                name,
                torch.as_tensor(values, dtype=torch.float32)[:, None, None],
                persistent=False,
            )
        lat = torch.as_tensor(LAT, dtype=torch.float32)
        lon = torch.as_tensor(LON, dtype=torch.float32)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij"
        )
        self.register_buffer("grid", torch.stack((xx, yy), -1)[None], persistent=False)
        self.register_buffer("coords", torch.stack((xx, yy))[None], persistent=False)
        self.register_buffer(
            "lon_phase", (lon * math.pi / 180).reshape(1, 1, 1, -1), persistent=False
        )
        dy = 10800 / (111195 * 0.25)
        self.register_buffer(
            "cell_units",
            torch.stack((dy / torch.cos(torch.deg2rad(lat)), torch.full_like(lat, dy)))[:, :, None],
            persistent=False,
        )
        b = width
        self.enc0 = block(23, b)
        self.enc1 = block(b, 2 * b)
        self.enc2 = block(2 * b, 3 * b)
        self.enc3 = block(3 * b, 4 * b)
        self.prior = nn.Conv2d(4 * b, 2 * latent, 1)
        self.posterior = nn.Sequential(
            nn.Conv2d(4 * b + 8, 3 * b, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(3 * b, 2 * latent, 1),
        )
        self.zlift = nn.Conv2d(latent, 4 * b, 1)
        self.dec2 = block(7 * b, 3 * b)
        self.dec1 = block(5 * b, 2 * b)
        self.dec0 = block(3 * b, b)
        self.output = nn.Conv2d(b, 13, 1)
        nn.init.normal_(self.output.weight, std=0.012)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.prior.bias)
        nn.init.normal_(self.prior.weight, std=0.01)

    def unpack(self, packed):
        return packed.float() * self.scale + self.offset

    def normalize(self, p):
        return (
            torch.cat(
                (
                    p[..., :4, :, :],
                    p[..., 4:5, :, :].clamp_min(0).log1p(),
                    p[..., 5:, :, :],
                ),
                -3,
            )
            - self.mean
        ) / self.std

    def physical(self, normalized):
        a = normalized.float() * self.std + self.mean
        return torch.cat(
            (
                a[..., :4, :, :],
                a[..., 4:5, :, :].clamp(0, math.log1p(500)).expm1(),
                a[..., 5:, :, :],
            ),
            -3,
        )

    def context(self, now, old, has_old, hour):
        b = len(now)
        phase = (hour % 24).float().reshape(b, 1, 1, 1) * (2 * math.pi / 24) + self.lon_phase
        # Use a four-year phase period with UTC epoch anchored to Jan 1; solar phase comes from longitude.
        season = (torch.remainder(hour, 35064).float() * (2 * math.pi / (365.25 * 24))).reshape(
            b, 1, 1, 1
        )
        grid_inputs = [
            self.coords.expand(b, -1, -1, -1),
            phase.sin(),
            phase.cos(),
            season.sin(),
            season.cos(),
            has_old.reshape(b, 1, 1, 1),
        ]
        features = torch.cat(
            (
                now,
                old * has_old.view(b, 1, 1, 1),
                *(f.expand(-1, -1, SIZE, SIZE) for f in grid_inputs),
            ),
            1,
        )
        h0 = self.enc0(features)
        h1 = self.enc1(F.avg_pool2d(h0, 2))
        h2 = self.enc2(F.avg_pool2d(h1, 2))
        h3 = self.enc3(F.avg_pool2d(h2, 2))
        return h0, h1, h2, h3

    def distribution(self, context, now, target=None):
        feature = F.avg_pool2d(context[-1], 2)
        params = (
            self.prior(feature)
            if target is None
            else self.posterior(torch.cat((feature, F.avg_pool2d(target - now, 16)), 1))
        )
        mu, logvar = params.float().chunk(2, 1)
        return mu, logvar.clamp(-6, 3)

    def draw(self, params, generator):
        mu, lv = params
        return mu + (lv * 0.5).exp() * torch.randn(
            mu.shape, dtype=mu.dtype, device=mu.device, generator=generator
        )

    def decode(self, now, context, z, output_head=None):
        h0, h1, h2, h3 = context
        h3 = h3 + up(self.zlift(z), h3)
        h2d = self.dec2(torch.cat((up(h3, h2), h2), 1))
        h1d = self.dec1(torch.cat((up(h2d, h1), h1), 1))
        h = self.dec0(torch.cat((up(h1d, h0), h0), 1))
        out = (self.output if output_head is None else output_head)(h).float()
        current = self.physical(now)
        # Steering uses 700 hPa and surface winds; learned local corrections can redirect a band.
        mix = torch.sigmoid(out[:, 9:10])
        wind = torch.lerp(current[:, :2], current[:, 5:7], mix)
        flow = 6 * torch.tanh((0.65 * wind * self.cell_units + 3 * torch.tanh(out[:, 7:9])) / 6)
        carried = F.grid_sample(
            current[:, 4:5],
            self.grid - flow.permute(0, 2, 3, 1) * (2 / (SIZE - 1)),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        carried = torch.lerp(current[:, 4:5], carried, torch.sigmoid(out[:, 10:11] + 1.2))
        # Existing rain may fade rapidly. The additive source can create rain at a dry location.
        rain = (
            carried * torch.exp(2.25 * torch.tanh(out[:, 11:12] - 0.18))
            + F.softplus(out[:, 12:13] - 0.90).square()
        ).clamp(0, 500)
        other = torch.cat((now[:, :4], now[:, 5:]), 1) + 2 * torch.tanh(out[:, :7] / 2)
        cloud = torch.sigmoid(torch.logit(current[:, 3:4].clamp(0.015, 0.985)) + out[:, 3:4])
        q = (other[:, 6:7] * self.std[7:8] + self.mean[7:8]).clamp(0, 40)
        return torch.cat(
            (
                other[:, :3],
                (cloud - self.mean[3:4]) / self.std[3:4],
                (rain.log1p() - self.mean[4:5]) / self.std[4:5],
                other[:, 4:6],
                (q - self.mean[7:8]) / self.std[7:8],
            ),
            1,
        )

    def sample(self, now, old, present, hour, generator, output_head=None):
        context = self.context(now, old, present, hour)
        return self.decode(
            now, context, self.draw(self.distribution(context, now), generator), output_head
        )
