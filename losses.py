"""Weighted training losses for Mosaic (GraphCast-style variable + latitude weighting).

Vendored from the internal `forecasting.training.losses` module — same math,
just pointed at this repo's own `config.py` instead of the internal package.
"""

import torch

from config import LEVELS, SL_VARS, PL_VARS


def compute_variable_weights(variables: list[str]) -> torch.Tensor:
    """Per-variable weights: pressure-level vars by level/mean(levels), fixed surface weights.

    https://github.com/google-deepmind/graphcast/blob/5e63ba030f6438d0a97521b30360b7c95d28796a/graphcast/losses.py#L97
    """
    levels = torch.tensor(LEVELS, dtype=torch.float32)
    level_weights = {level: level / torch.mean(levels) for level in LEVELS}
    surface_weights = {
        "2m_temperature": 1.0,
        "10m_u_component_of_wind": 0.1,
        "10m_v_component_of_wind": 0.1,
        "mean_sea_level_pressure": 0.1,
    }

    weights = torch.empty(len(variables), dtype=torch.float32)
    for idx, var in enumerate(variables):
        if var in SL_VARS:
            weights[idx] = surface_weights[var]
        else:
            var_name, level = var.rsplit('_', 1)
            if var_name in PL_VARS:
                weights[idx] = level_weights[int(level)]
            else:
                raise ValueError(f"Unknown variable {var} for weight computation.")

    return weights


def compute_latitude_weights(latitude: torch.Tensor) -> torch.Tensor:
    """Area (cos-latitude) weights, normalized to mean 1."""
    lat_weights = torch.cos(torch.deg2rad(latitude))
    lat_weights = lat_weights / lat_weights.mean()
    return lat_weights


def compute_weighted_mse(predictions, targets, var_weights, lat_weights):
    """predictions: (batch, ensemble, lon, lat, channels). targets: (batch, lon, lat, channels)."""
    return torch.mean(var_weights * lat_weights[None, None, None, :, None] * (predictions - targets[:, None]) ** 2)


def compute_weighted_mae(predictions, targets, var_weights, lat_weights):
    return torch.mean(var_weights * lat_weights[None, None, None, :, None] * torch.abs(predictions - targets[:, None]))


def compute_weighted_crps(predictions, targets, var_weights, lat_weights):
    """Continuous ranked probability score (CRPS), estimated from the ensemble:

        fCRPS(x^(1:N), y) = (1/N) sum_n |x_n - y| - 1/(2N(N-1)) sum_(n,n') |x_n - x_n'|
    """
    batch, N, lon, lat, channels = predictions.shape

    targets_expanded = targets.unsqueeze(1).expand(batch, N, lon, lat, channels)
    term1 = torch.mean(torch.abs(predictions - targets_expanded), dim=1)

    pred_i = predictions.unsqueeze(2).expand(batch, N, N, lon, lat, channels)
    pred_j = predictions.unsqueeze(1).expand(batch, N, N, lon, lat, channels)
    term2 = torch.sum(torch.abs(pred_i - pred_j), dim=(1, 2)) / (2 * N * (N - 1))

    fcrps = term1 - term2

    var_weights_expanded = var_weights.view(1, 1, 1, channels).expand(batch, lon, lat, channels)
    lat_weights_expanded = lat_weights.view(1, 1, lat, 1).expand(batch, lon, lat, channels)

    return torch.mean(var_weights_expanded * lat_weights_expanded * fcrps)
