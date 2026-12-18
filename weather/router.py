"""Choose one regional rain model from a single physical 80×80 opening map.

The classifier is fitted only on calm 2022–23 openings. It ranks the risk that
the central region will contain at least eight heavy-rain cells 24 hours later.
The same choice applies to all eight steps of a simulated day.
"""

import numpy as np

NAMES = (
    "center_mean_log_rain",
    "center_fraction_1mm",
    "center_cloud_fraction",
    "center_moisture",
    "center_p90_moisture",
    "center_cloud_moisture",
    "center_u700",
    "center_v700",
    "center_surface_convergence",
    "incoming_area_fraction",
    "incoming_mean_log_rain",
    "incoming_fraction_1mm",
    "incoming_cloud_moisture",
)
FORMAT = "hawaii_onset_routing_v1"
CROP = slice(8, 72)
ROW, COL = np.ogrid[:80, :80]
METRES_PER_ROW = 0.25 * 111195.0
METRES_PER_COL = METRES_PER_ROW * np.cos(np.deg2rad(10.5 + ROW * 0.25))
HALO = (ROW < 8) | (ROW >= 72) | (COL < 8) | (COL >= 72)


def features(opening):
    if hasattr(opening, "detach"):
        opening = opening.detach().float().cpu().numpy()
    a = np.asarray(opening, dtype=np.float64)
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4 or a.shape[1:] != (8, 80, 80) or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError(
            "Supply finite physical weather fields with shape [8,80,80] or [B,8,80,80]."
        )
    u10, v10, _, cloud, rain, u700, v700, moisture = a.transpose(1, 0, 2, 3)
    if np.any(rain < 0):
        raise ValueError("Opening rainfall must be nonnegative mm accumulated in three hours.")
    cloud_moisture = cloud * moisture
    # 12h projected using the opening wind only. Associate surrounding cells
    # with an inward trajectory that would end within the central crop.
    to_y = ROW + (12 * 3600) * v700 / METRES_PER_ROW
    to_x = COL + (12 * 3600) * u700 / METRES_PER_COL
    incoming = HALO & (to_y >= 8) & (to_y < 72) & (to_x >= 8) & (to_x < 72)
    incoming_size = incoming.sum((1, 2))
    du = (u10[:, 8:72, 9:73] - u10[:, 8:72, 7:71]) / (2 * METRES_PER_COL[CROP])
    dv = (v10[:, 9:73, 8:72] - v10[:, 7:71, 8:72]) / (2 * METRES_PER_ROW)
    convergence = np.maximum(-(du + dv), 0) * 3600

    def center(x):
        return x[:, CROP, CROP].mean((1, 2))

    def upstream(x):
        return (incoming * x).sum((1, 2)) / np.maximum(1, incoming_size)

    x = np.column_stack(
        (
            center(np.log1p(rain)),
            center(rain >= 1),
            center(cloud),
            center(moisture),
            np.quantile(moisture[:, CROP, CROP], 0.9, axis=(1, 2)),
            center(cloud_moisture),
            center(u700),
            center(v700),
            convergence.mean((1, 2)),
            incoming_size / HALO.sum(),
            upstream(np.log1p(rain)),
            upstream(rain >= 1),
            upstream(cloud_moisture),
        )
    )
    calm = (rain[:, CROP, CROP] >= 5.0).sum((1, 2)) <= 2
    return x, calm


def estimate(x, config):
    if config["format"] != FORMAT or tuple(config["features"]) != NAMES:
        raise ValueError("Incompatible opening-map classifier.")
    z = (x - np.asarray(config["mean"])) / np.asarray(config["scale"])
    score = (z * np.asarray(config["coefficients"])).sum(1) + config["bias"]
    return np.exp(-np.logaddexp(0, -score))


def assess(opening, config):
    x, calm = features(opening)
    score = estimate(x, config)
    return score, calm, calm & (score >= config["threshold"])


def logistic_fit(x, y):
    """Minimize summed binary cross entropy plus 0.5 times the squared L2 norm."""
    from scipy.optimize import minimize
    from scipy.special import expit

    if len(np.unique(y)) != 2:
        raise ValueError("Training openings must include both event labels.")
    mu = x.mean(0)
    std = x.std(0)
    std[std < 1e-9] = 1
    a = (x - mu) / std

    def objective(weights):
        coef, bias = weights[:-1], weights[-1]
        z = a @ coef + bias
        diff = expit(z) - y
        return (
            np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (coef @ coef),
            np.r_[a.T @ diff + coef, diff.sum()],
        )

    res = minimize(
        objective,
        np.zeros(a.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-8},
    )
    if not res.success:
        raise RuntimeError(f"Logistic fit failed: {res.message}")
    config = {
        "format": FORMAT,
        "features": list(NAMES),
        "mean": mu.tolist(),
        "scale": std.tolist(),
        "coefficients": res.x[:-1].tolist(),
        "bias": float(res.x[-1]),
    }
    config["threshold"] = float(np.quantile(estimate(x, config), 0.80))
    return config


def fit_router(training):
    """Use calm openings from the training split to fit the day-ahead classifier."""
    from .grid import physical

    features_by_batch, labels = [], []
    for start in range(0, len(training.starts), 12):
        ids = training.starts[start : start + 12]
        x, calm = features(physical(training.maps[ids]))
        # The last two 3-hour intervals end at +21 and +24 h. Units here are 0.01 mm.
        rain = (
            training.maps[ids + 7, 4, CROP, CROP].astype("int32")
            + training.maps[ids + 8, 4, CROP, CROP]
        )
        event = (rain >= 1000).sum((1, 2)) >= 8
        features_by_batch.append(x[calm])
        labels.append(event[calm])
    return logistic_fit(np.concatenate(features_by_batch), np.concatenate(labels).astype(float))
